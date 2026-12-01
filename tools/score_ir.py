#!/usr/bin/env python3
"""Compact LLM-ergonomic Score Intermediate Representation (IR), cross-section motif diff,
and non-destructive patch layer (`score/patches.json`)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path
from typing import Any

TOOLS_DIR = Path(__file__).resolve().parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from music_theory import (
    beat_group_slots,
    midi_to_name,
    name_to_midi,
    parse_meter,
    resolve_tuning,
)


def default_patches_doc() -> dict[str, Any]:
    return {"version": 1, "patches": []}


def load_patches(bundle: Path) -> dict[str, Any]:
    path = bundle / "score" / "patches.json"
    if not path.exists():
        return default_patches_doc()
    return json.loads(path.read_text(encoding="utf-8"))


def save_patches(bundle: Path, doc: dict[str, Any]) -> Path:
    score_dir = bundle / "score"
    score_dir.mkdir(parents=True, exist_ok=True)
    path = score_dir / "patches.json"
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return path


def _parse_pitch_value(pitch_val: Any) -> int:
    if isinstance(pitch_val, int):
        return pitch_val
    if isinstance(pitch_val, str):
        if pitch_val.isdigit():
            return int(pitch_val)
        return name_to_midi(pitch_val)
    raise ValueError(f"Unsupported pitch value: {pitch_val!r}")


def _infer_string_fret(written_midi: int, open_strings: list[int], max_fret: int = 15) -> tuple[int | None, int | None]:
    best: tuple[float, int, int] | None = None
    for idx, open_midi in enumerate(open_strings):
        fret = written_midi - open_midi
        if 0 <= fret <= max_fret:
            string_num = len(open_strings) - idx
            cost = 0.0 if fret == 0 else (1.5 + 0.35 * fret)
            if best is None or cost < best[0]:
                best = (cost, string_num, fret)
    if best is None:
        return None, None
    return best[1], best[2]


def _make_note_dict(
    spec: dict[str, Any],
    capo: int,
    open_strings: list[int],
    slot_time: float,
    subdivision: int,
) -> dict[str, Any]:
    w_midi = _parse_pitch_value(spec.get("pitch", spec.get("written_midi")))
    s_midi = w_midi + capo
    dur_slots = int(spec.get("dur_slots", spec.get("dur_eighths", 1)))
    string = spec.get("string")
    fret = spec.get("fret")
    if string is None or fret is None:
        string, fret = _infer_string_fret(w_midi, open_strings)
    return {
        "written_midi": w_midi,
        "written_name": midi_to_name(w_midi),
        "sounding_name": midi_to_name(s_midi),
        "dur_eighths": max(1, round(dur_slots / (subdivision // 8))),
        "dur_slots": dur_slots,
        "amplitude": float(spec.get("amplitude", 0.85)),
        "cqt_confidence": float(spec.get("cqt_confidence", 1.0)),
        "low_confidence": False,
        "out_of_key": False,
        "articulation": spec.get("articulation"),
        "start_sec": slot_time,
        "string": string,
        "fret": fret,
        "patched": True,
    }


def apply_patches(
    quant_data: dict[str, Any],
    patches_doc: dict[str, Any] | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Apply non-destructive declarative patches onto a deep copy of quantized_measures data."""
    data = copy.deepcopy(quant_data)
    if not patches_doc or not patches_doc.get("patches"):
        return data, []

    analysis = data["analysis"]
    capo = int(analysis.get("capo", 0))
    subdivision = int(analysis.get("subdivision", 8))
    _, _, open_strings = resolve_tuning(analysis.get("tuning", "EADGBE"))
    def _reindex_measures() -> dict[int, dict[str, Any]]:
        for new_idx, m_obj in enumerate(data["measures"], start=1):
            m_obj["measure"] = new_idx
        analysis["estimated_measures"] = len(data["measures"])
        return {int(m["measure"]): m for m in data["measures"]}

    measures_by_num = {int(m["measure"]): m for m in data["measures"]}
    log: list[dict[str, Any]] = []

    for idx, patch in enumerate(patches_doc["patches"]):
        op = patch.get("op")
        entry: dict[str, Any] = {"index": idx, "op": op, "applied": False}

        if op == "copy_measure":
            src_m = measures_by_num.get(int(patch["from_measure"]))
            dst_m = measures_by_num.get(int(patch["to_measure"]))
            if not src_m or not dst_m:
                entry["warning"] = "Source or destination measure not found"
            else:
                for dst_sl, src_sl in zip(dst_m["slots"], src_m["slots"]):
                    dst_sl["notes"] = copy.deepcopy(src_sl["notes"])
                    for n in dst_sl["notes"]:
                        n["patched"] = True
                entry["applied"] = True
            log.append(entry)
            continue

        if op == "insert_measure":
            if not data["measures"]:
                entry["warning"] = "Cannot insert measure into an empty score"
                log.append(entry)
                continue
            ref_m = data["measures"][0]
            bar_slots = len(ref_m["slots"])
            slot_sec = float(analysis.get("grid", {}).get("slot_sec", analysis.get("grid", {}).get("eighth_sec", 0.2)))
            if "before_measure" in patch:
                pos = max(0, min(len(data["measures"]), int(patch["before_measure"]) - 1))
            elif "after_measure" in patch:
                pos = max(0, min(len(data["measures"]), int(patch["after_measure"])))
            else:
                pos = len(data["measures"])
            if pos > 0:
                prev_m = data["measures"][pos - 1]
                start_sec = round(float(prev_m.get("start_sec", 0.0)) + bar_slots * slot_sec, 3)
            else:
                start_sec = round(float(data["measures"][0].get("start_sec", 0.0)), 3)
            new_slots = [
                {
                    "beat_eighth": s + 1,
                    "slot_index": s + 1,
                    "time_sec": round(start_sec + s * slot_sec, 3),
                    "notes": [],
                }
                for s in range(bar_slots)
            ]
            data["measures"].insert(pos, {"measure": pos + 1, "start_sec": start_sec, "slots": new_slots})
            measures_by_num = _reindex_measures()
            entry["applied"] = True
            entry["inserted_at"] = pos + 1
            log.append(entry)
            continue

        m_num = int(patch.get("measure", 0))
        measure = measures_by_num.get(m_num)
        if not measure:
            entry["warning"] = f"Measure {m_num} not found"
            log.append(entry)
            continue

        if op == "delete_measure":
            if len(data["measures"]) <= 1:
                entry["warning"] = "Cannot delete the only remaining measure"
            else:
                data["measures"] = [m for m in data["measures"] if int(m["measure"]) != m_num]
                measures_by_num = _reindex_measures()
                entry["applied"] = True
            log.append(entry)
            continue

        if op == "shift_measure":
            shift = int(patch.get("slots", patch.get("shift", 0)))
            n_slots = len(measure["slots"])
            if shift == 0:
                entry["warning"] = "shift_measure requires non-zero 'slots'"
            else:
                old_lists = [copy.deepcopy(sl["notes"]) for sl in measure["slots"]]
                new_lists: list[list[dict[str, Any]]] = [[] for _ in range(n_slots)]
                moved = 0
                dropped = 0
                for s_i, notes in enumerate(old_lists):
                    dst_i = s_i + shift
                    if 0 <= dst_i < n_slots:
                        for n in notes:
                            n["patched"] = True
                        new_lists[dst_i] = notes
                        moved += len(notes)
                    else:
                        dropped += len(notes)
                for sl, notes in zip(measure["slots"], new_lists):
                    sl["notes"] = notes
                entry["applied"] = moved > 0 or dropped > 0
                entry["notes_moved"] = moved
                if dropped:
                    entry["notes_dropped"] = dropped
            log.append(entry)
            continue

        if op == "clear_measure":
            for sl in measure["slots"]:
                sl["notes"] = []
            entry["applied"] = True
            log.append(entry)
            continue

        if op == "transpose_measure":
            semi = int(patch.get("semitones", 0))
            min_midi = patch.get("only_above_midi")
            max_midi = patch.get("only_below_midi")
            changed = 0
            for sl in measure["slots"]:
                for n in sl["notes"]:
                    if min_midi is not None and n["written_midi"] <= int(min_midi):
                        continue
                    if max_midi is not None and n["written_midi"] >= int(max_midi):
                        continue
                    new_w = n["written_midi"] + semi
                    n["written_midi"] = new_w
                    n["written_name"] = midi_to_name(new_w)
                    n["sounding_name"] = midi_to_name(new_w + capo)
                    s, f = _infer_string_fret(new_w, open_strings)
                    n["string"], n["fret"] = s, f
                    n["patched"] = True
                    changed += 1
            entry["applied"] = changed > 0
            entry["notes_changed"] = changed
            log.append(entry)
            continue

        slot_num = int(patch.get("slot", 0))
        if slot_num < 1 or slot_num > len(measure["slots"]):
            entry["warning"] = f"Slot {slot_num} out of range (1..{len(measure['slots'])})"
            log.append(entry)
            continue
        sl = measure["slots"][slot_num - 1]
        slot_time = float(sl.get("time_sec", measure.get("start_sec", 0.0)))

        if op == "delete_note":
            target_midi = _parse_pitch_value(patch["pitch"]) if "pitch" in patch else None
            target_str = patch.get("string")
            before = len(sl["notes"])
            kept = []
            for n in sl["notes"]:
                match_p = target_midi is None or n["written_midi"] == target_midi
                match_s = target_str is None or n.get("string") == int(target_str)
                if match_p and match_s:
                    continue
                kept.append(n)
            sl["notes"] = kept
            entry["applied"] = len(kept) < before
            entry["removed"] = before - len(kept)
            if not entry["applied"]:
                entry["warning"] = "No matching note found to delete"

        elif op == "add_note":
            note_obj = _make_note_dict(patch, capo, open_strings, slot_time, subdivision)
            sl["notes"] = [n for n in sl["notes"] if n["written_midi"] != note_obj["written_midi"]]
            sl["notes"].append(note_obj)
            sl["notes"].sort(key=lambda x: x["written_midi"])
            entry["applied"] = True

        elif op == "replace_slot":
            new_notes = [_make_note_dict(ns, capo, open_strings, slot_time, subdivision) for ns in patch.get("notes", [])]
            new_notes.sort(key=lambda x: x["written_midi"])
            sl["notes"] = new_notes
            entry["applied"] = True

        elif op == "set_fret":
            target_midi = _parse_pitch_value(patch["pitch"])
            matched = 0
            for n in sl["notes"]:
                if n["written_midi"] == target_midi:
                    n["string"] = int(patch["string"])
                    n["fret"] = int(patch["fret"])
                    n["patched"] = True
                    matched += 1
            entry["applied"] = matched > 0
            if not matched:
                entry["warning"] = f"Pitch {patch['pitch']} not found in M{m_num} slot {slot_num}"

        elif op == "set_duration":
            target_midi = _parse_pitch_value(patch["pitch"]) if "pitch" in patch else None
            dur_slots = int(patch["dur_slots"])
            matched = 0
            for n in sl["notes"]:
                if target_midi is None or n["written_midi"] == target_midi:
                    n["dur_slots"] = dur_slots
                    n["dur_eighths"] = max(1, round(dur_slots / (subdivision // 8)))
                    n["patched"] = True
                    matched += 1
            entry["applied"] = matched > 0
        elif op == "set_articulation":
            target_midi = _parse_pitch_value(patch["pitch"]) if "pitch" in patch else None
            art_val = patch.get("articulation")
            matched = 0
            for n in sl["notes"]:
                if target_midi is None or n["written_midi"] == target_midi:
                    n["articulation"] = art_val
                    if "bend_alter" in patch:
                        n["bend_alter"] = patch["bend_alter"]
                    n["patched"] = True
                    matched += 1
            entry["applied"] = matched > 0
            if not matched:
                entry["warning"] = f"No matching note found in M{m_num} slot {slot_num}"
        else:
            entry["warning"] = f"Unknown patch op: {op!r}"

        log.append(entry)

    return data, log


def format_note_token(n: dict[str, Any]) -> str:
    name = n["written_name"]
    dur = int(n.get("dur_slots", n.get("dur_eighths", 1)))
    s = n.get("string")
    f = n.get("fret")
    coord = f"({s}:{f})" if s is not None and f is not None else ""
    dur_tag = f"/{dur}" if dur > 1 else ""
    art = n.get("articulation")
    art_map = {
        "slide_or_bend": "~",
        "hammer_on": "h",
        "pull_off": "p",
        "slide": "/",
        "bend": "^",
        "accent": ">",
        "staccato": "'",
        "tenuto": "_",
        "marcato": "!",
        "scoop": "s",
    }
    art_tag = art_map.get(str(art), "") if art else ""
    conf_tag = "?k" if n.get("out_of_key") else ("?" if n.get("low_confidence") else "")
    patch_tag = "*" if n.get("patched") else ""
    return f"{name}{coord}{dur_tag}{art_tag}{conf_tag}{patch_tag}"


def render_compact_view(
    quant_data: dict[str, Any],
    sections: dict[int, str] | dict[str, str] | None = None,
    measure_scores: dict[int, dict[str, Any]] | None = None,
    measures_filter: set[int] | None = None,
) -> str:
    """Render a compact, high-signal text Score IR (~1 line per bar) optimized for LLM reasoning."""
    analysis = quant_data["analysis"]
    meter_num, meter_den = parse_meter(analysis["meter"])
    subdivision = int(analysis.get("subdivision", 8))
    group_sz = beat_group_slots(meter_num, meter_den, subdivision)
    grid = analysis.get("grid", {})
    bpm_label = (
        f"dotted_q={grid.get('dotted_quarter_bpm')} BPM"
        if meter_den == 8
        else f"q={grid.get('quarter_bpm')} BPM"
    )
    capo = int(analysis.get("capo", 0))
    capo_s = f" + Capo {capo}" if capo > 0 else ""
    inst_lbl = analysis.get("instrument") or "instrument"
    tuning_part = f"{analysis['tuning']}{capo_s}" if analysis.get("tuning") else inst_lbl

    sec_map: dict[int, str] = {}
    if sections:
        for k, v in sections.items():
            sec_map[int(k)] = str(v)

    lines = [
        f"# Score View | {analysis['meter']} | {tuning_part} | {bpm_label} | 1/{subdivision} grid | {len(quant_data['measures'])} bars",
        "# Legend: Pitch(str:fret)/dur | ~ slide/bend | h/p hammer/pull | ? low-conf | ?k out-of-key | * patched | . rest",
    ]

    for m in quant_data["measures"]:
        m_num = int(m["measure"])
        if measures_filter and m_num not in measures_filter:
            continue
        sec_tag = f" [{sec_map[m_num]}]" if m_num in sec_map else ""
        score_tag = ""
        if measure_scores and m_num in measure_scores:
            ms = measure_scores[m_num]
            pe = ms.get("pitch_exact_similarity")
            cs = ms.get("chroma_similarity")
            flag = " !" if ms.get("flagged") else ""
            if pe is not None:
                score_tag = f" pe={pe:.2f}/ch={cs:.2f}{flag}"
            elif cs is not None:
                score_tag = f" ch={cs:.2f}{flag}"

        groups: list[str] = []
        slots = m["slots"]
        for g_start in range(0, len(slots), group_sz):
            g_slots = slots[g_start : g_start + group_sz]
            tokens = []
            for sl in g_slots:
                notes = sorted(sl["notes"], key=lambda x: x["written_midi"])
                if not notes:
                    tokens.append(".")
                else:
                    tokens.append("+".join(format_note_token(n) for n in notes))
            groups.append(" ".join(tokens))

        lines.append(f"M{m_num:02d} @{float(m['start_sec']):5.2f}s{sec_tag}{score_tag} | " + " | ".join(groups))

    return "\n".join(lines) + "\n"


def diff_sections(
    quant_data: dict[str, Any],
    sections: dict[int, str] | dict[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Compare parallel repeated sections (e.g. A vs A' or 4-bar half-phrases) to spot missing bass or slot shifts."""
    measures = quant_data.get("measures", [])
    by_num = {int(m["measure"]): m for m in measures}
    if len(measures) < 8:
        return []

    # Determine section starts from manifest or analysis.section_suggestions
    sec_list: list[tuple[int, str]] = []
    if sections:
        sec_list = sorted((int(k), str(v)) for k, v in sections.items())
    else:
        for s in quant_data.get("analysis", {}).get("section_suggestions", []):
            sec_list.append((int(s["measure"]), str(s["label"])))

    # Group sections sharing a base letter (e.g. "A" and "A'", "A1" and "A2")
    groups: dict[str, list[tuple[int, str]]] = {}
    for start_m, lbl in sec_list:
        base = lbl.rstrip("'0123456789").strip() or lbl
        groups.setdefault(base, []).append((start_m, lbl))

    pairs_to_compare: list[tuple[str, int, str, int, int]] = []
    for base, occs in groups.items():
        if len(occs) >= 2:
            s1, l1 = occs[0]
            # Span length = distance to next section start (default 8)
            next_starts = [m for m, _ in sec_list if m > s1]
            span = (next_starts[0] - s1) if next_starts else 8
            for s2, l2 in occs[1:]:
                pairs_to_compare.append((l1, s1, l2, s2, min(span, len(measures) - s2 + 1)))

    # Also compare 4-bar half-phrases inside the first 8-bar section if span == 8
    if not pairs_to_compare and len(measures) >= 8:
        pairs_to_compare.append(("M1-4", 1, "M5-8", 5, 4))

    diffs: list[dict[str, Any]] = []
    for l1, s1, l2, s2, span in pairs_to_compare:
        bar_comparisons: list[dict[str, Any]] = []
        for offset in range(span):
            m1 = by_num.get(s1 + offset)
            m2 = by_num.get(s2 + offset)
            if not m1 or not m2:
                continue
            p1 = {n["written_name"] for sl in m1["slots"] for n in sl["notes"]}
            p2 = {n["written_name"] for sl in m2["slots"] for n in sl["notes"]}
            only_1 = sorted(p1 - p2)
            only_2 = sorted(p2 - p1)
            # Check for a 1-slot beat shift between parallel bars
            n1_slots = [len(sl["notes"]) > 0 for sl in m1["slots"]]
            n2_slots = [len(sl["notes"]) > 0 for sl in m2["slots"]]
            exact_overlap = sum(a and b for a, b in zip(n1_slots, n2_slots))
            shift_p1 = sum(a and b for a, b in zip(n1_slots[:-1], n2_slots[1:]))
            shift_m1 = sum(a and b for a, b in zip(n1_slots[1:], n2_slots[:-1]))
            shift_hint = None
            if shift_p1 > exact_overlap + 1:
                shift_hint = f"M{s2 + offset} looks shifted +1 slot late vs M{s1 + offset}"
            elif shift_m1 > exact_overlap + 1:
                shift_hint = f"M{s2 + offset} looks shifted -1 slot early vs M{s1 + offset}"

            if only_1 or only_2 or shift_hint:
                bar_comparisons.append(
                    {
                        "bar_a": s1 + offset,
                        "bar_b": s2 + offset,
                        "only_in_a": only_1,
                        "only_in_b": only_2,
                        "shift_hint": shift_hint,
                    }
                )
        diffs.append({"section_a": f"{l1}@M{s1}", "section_b": f"{l2}@M{s2}", "length": span, "bar_diffs": bar_comparisons})
    return diffs
