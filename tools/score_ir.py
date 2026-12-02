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
    OPEN_GUITAR_SHAPES,
    beat_group_slots,
    diatonic_pitch_classes,
    infer_measure_chords,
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
        "dur_eighths": max(1, round(dur_slots / (subdivision / 8))),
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
                    n["dur_eighths"] = max(1, round(dur_slots / (subdivision / 8)))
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
    def _collect_pairs(s_list: list[tuple[int, str]]) -> list[tuple[str, int, str, int, int]]:
        grps: dict[str, list[tuple[int, str]]] = {}
        for start_m, lbl in s_list:
            base = lbl.rstrip("'0123456789").strip() or lbl
            grps.setdefault(base, []).append((start_m, lbl))
        out: list[tuple[str, int, str, int, int]] = []
        for _base, occs in grps.items():
            if len(occs) >= 2:
                s1, l1 = occs[0]
                next_starts = [m for m, _ in s_list if m > s1]
                span = (next_starts[0] - s1) if next_starts else 8
                for s2, l2 in occs[1:]:
                    out.append((l1, s1, l2, s2, min(span, len(measures) - s2 + 1)))
        return out

    pairs_to_compare: list[tuple[str, int, str, int, int]] = []
    if sections:
        sec_list = sorted((int(k), str(v)) for k, v in sections.items())
        pairs_to_compare = _collect_pairs(sec_list)

    # If user-named sections (e.g. Intro/Verse/Chorus) have no repeated base letters,
    # check analysis.section_suggestions (e.g. A@M1 vs A'@M9) before falling back to M1-4 vs M5-8.
    if not pairs_to_compare:
        sugg_list = [
            (int(s["measure"]), str(s["label"]))
            for s in quant_data.get("analysis", {}).get("section_suggestions", [])
        ]
        if sugg_list:
            pairs_to_compare = _collect_pairs(sorted(sugg_list))

    # Final fallback: compare 4-bar half-phrases inside the first 8-bar section
    # (skipping a rest-padded pickup bar so phrase halves are compared bar-for-bar)
    if not pairs_to_compare and len(measures) >= 8:
        def _pcs(num: int) -> set[str]:
            m = by_num.get(num)
            return {n["written_name"] for sl in m["slots"] for n in sl["notes"]} if m else set()

        def _phrase_match(start: int) -> float:
            tot = 0.0
            for k in range(4):
                a, b = _pcs(start + k), _pcs(start + 4 + k)
                tot += len(a & b) / max(1, len(a | b))
            return tot

        s1 = 2 if (len(measures) >= 9 and _phrase_match(2) > _phrase_match(1) + 0.4) else 1
        pairs_to_compare.append((f"M{s1}-{s1 + 3}", s1, f"M{s1 + 4}-{s1 + 7}", s1 + 4, 4))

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


def _assign_strum_slot_frets(
    notes: list[dict[str, Any]],
    open_midis: list[int],
    chord_text: str | None,
    tuning_label: str,
    max_fret: int = 12,
    max_poly: int = 5,
) -> list[dict[str, Any]]:
    """Assign idiomatic low-position/open guitar chord frets with zero duplicate strings and <= max_poly notes."""
    if not notes:
        return []

    n_strings = len(open_midis)
    # Deduplicate by written_midi keeping strongest amplitude
    by_midi: dict[int, dict[str, Any]] = {}
    for n in notes:
        m = int(n["written_midi"])
        if m not in by_midi or float(n.get("amplitude", 0.5)) > float(by_midi[m].get("amplitude", 0.5)):
            by_midi[m] = n
    uniq = sorted(by_midi.values(), key=lambda x: int(x["written_midi"]))

    # Resolve micro-coalesced same-string hammer-on/pull-off clashes (notes 1-2 semitones apart in a strum slot):
    # keep the stronger note (preferring canonical chord-shape tones) so we never push a passing tone to fret 7-9!
    shape = OPEN_GUITAR_SHAPES.get(chord_text or "", {}) if tuning_label == "EADGBE" else {}
    shape_midi_to_coord: dict[int, tuple[int, int]] = {}
    for st_num, fr in shape.items():
        idx = n_strings - st_num  # string 6 -> index 0, string 1 -> index 5
        if 0 <= idx < n_strings:
            shape_midi_to_coord[open_midis[idx] + fr] = (st_num, fr)

    declashed: list[dict[str, Any]] = []
    for n in uniq:
        wm = int(n["written_midi"])
        if declashed and (wm - int(declashed[-1]["written_midi"])) <= 2:
            prev = declashed[-1]
            prev_score = float(prev.get("amplitude", 0.5)) + (0.35 if int(prev["written_midi"]) in shape_midi_to_coord else 0.0)
            cur_score = float(n.get("amplitude", 0.5)) + (0.35 if wm in shape_midi_to_coord else 0.0)
            if cur_score > prev_score:
                declashed[-1] = n
        else:
            declashed.append(n)
    uniq = declashed

    # Cap to max_poly keeping lowest bass + highest top voice + strongest inner notes
    if len(uniq) > max_poly:
        low = uniq[0]
        high = uniq[-1]
        mid = sorted(uniq[1:-1], key=lambda x: float(x.get("amplitude", 0.5)), reverse=True)[: max_poly - 2]
        uniq = sorted([low, *mid, high], key=lambda x: int(x["written_midi"]))

    strum_max_fret = min(max_fret, 5) if tuning_label == "EADGBE" else max_fret
    used_strings: set[int] = set()
    assigned: list[dict[str, Any]] = []
    # Assign lowest-to-highest so bass notes always get their natural low string
    for n in uniq:
        wm = int(n["written_midi"])
        chosen: tuple[int, int] | None = None

        # 1. Exact open-chord shape match on an unused string
        if wm in shape_midi_to_coord:
            st_c, fr_c = shape_midi_to_coord[wm]
            if st_c not in used_strings:
                chosen = (st_c, fr_c)

        # 2. Otherwise pick the lowest playable fret (0..strum_max_fret) on an unused string
        if chosen is None:
            cands: list[tuple[float, int, int]] = []
            for idx, open_m in enumerate(open_midis):
                fr = wm - open_m
                st_num = n_strings - idx
                if st_num in used_strings or fr < 0 or fr > strum_max_fret:
                    continue
                # Strongly prefer open strings and frets 0..4 for strummy rhythm guitar
                cost = float(fr) * (0.8 if fr <= 4 else 1.8) + (0.0 if fr == 0 else 0.3)
                cands.append((cost, st_num, fr))
            # Allow higher fret ONLY if it's a genuinely high treble note above string 1 fret 5
            if not cands and wm > (open_midis[-1] + strum_max_fret):
                for idx, open_m in enumerate(open_midis):
                    fr = wm - open_m
                    st_num = n_strings - idx
                    if st_num in used_strings or fr < 0 or fr > max_fret:
                        continue
                    cands.append((float(fr), st_num, fr))
            if cands:
                cands.sort(key=lambda t: (t[0], -t[1]))
                chosen = (cands[0][1], cands[0][2])

        if chosen is not None:
            used_strings.add(chosen[0])
            nc = copy.deepcopy(n)
            nc["string"] = chosen[0]
            nc["fret"] = chosen[1]
            assigned.append(nc)

    # Enforce playable <= 4 fret span on fretted notes (drop weakest outlier if needed)
    while True:
        fretted = [(i, int(x["fret"])) for i, x in enumerate(assigned) if int(x.get("fret", 0)) > 0]
        if len(fretted) < 2:
            break
        f_vals = [f for _, f in fretted]
        if max(f_vals) - min(f_vals) <= 4:
            break
        # Drop the highest-fret note if it's an outlier above fret 5, else weakest fretted note
        drop_idx = max(fretted, key=lambda t: (t[1] > 5, -float(assigned[t[0]].get("amplitude", 0.5))))[0]
        assigned.pop(drop_idx)

    return sorted(assigned, key=lambda x: int(x["written_midi"]))


def simplify_strum_measures(
    quant_data: dict[str, Any],
    key_name: str = "C",
) -> dict[str, Any]:
    """Transform raw polyphonic guitar measures into a clean, playable strummy rhythm-guitar arrangement.

    - Coalesces 16th-note pick-sweep strum-shatter onto a clean 1/8 rhythmic grid (preserving 8th bass walks)
    - Suppresses phantom single-note sustain re-triggers and weak out-of-key bleed
    - Infers MusicXML chord symbols (`chords`) per bar / half-bar
    - Re-frets chords into idiomatic open / low-position guitar shapes with zero duplicate strings
    """
    data = copy.deepcopy(quant_data)
    analysis = data.setdefault("analysis", {})
    sub = int(analysis.get("subdivision", 8))
    tuning_label, _spec, open_midis = resolve_tuning(str(analysis.get("tuning") or "EADGBE"))
    max_fret = min(12, int(analysis.get("max_fret", 12) or 12))
    diatonic = diatonic_pitch_classes(key_name)

    # Step 1: Collapse 1/16 -> 1/8 by coalescing micro-arpeggiated pick-sweeps within each 8th window
    if sub == 16:
        for m in data.get("measures", []):
            old_slots = m.get("slots", [])
            n_new = max(1, len(old_slots) // 2)
            new_slots: list[dict[str, Any]] = []
            for k in range(n_new):
                s_even = old_slots[2 * k] if 2 * k < len(old_slots) else {"slot": k + 1, "notes": []}
                s_odd = old_slots[2 * k + 1] if (2 * k + 1) < len(old_slots) else {"slot": k + 1, "notes": []}
                merged_notes: list[dict[str, Any]] = []
                for n in s_even.get("notes", []):
                    nc = copy.deepcopy(n)
                    d = int(nc.get("dur_slots", nc.get("dur_eighths", 2)))
                    nc["dur_slots"] = max(1, (d + 1) // 2)
                    nc["dur_eighths"] = nc["dur_slots"]
                    merged_notes.append(nc)
                for n in s_odd.get("notes", []):
                    nc = copy.deepcopy(n)
                    d = int(nc.get("dur_slots", nc.get("dur_eighths", 2)))
                    nc["dur_slots"] = max(1, (d + 1) // 2)
                    nc["dur_eighths"] = nc["dur_slots"]
                    merged_notes.append(nc)
                new_slots.append(
                    {
                        "slot": k + 1,
                        "time_sec": s_even.get("time_sec", 0.0),
                        "notes": merged_notes,
                    }
                )
            m["slots"] = new_slots

        analysis["subdivision"] = 8
        grid = analysis.get("grid")
        if isinstance(grid, dict):
            grid["subdivision"] = 8
            if "eighth_sec" in grid:
                grid["slot_sec"] = grid["eighth_sec"]

    # Step 2: Infer bar / half-bar chord symbols from the coalesced notes
    chord_map = infer_measure_chords(data.get("measures", []), key_name=key_name)

    # Track the active chord symbol at every (measure, slot_0based)
    active_chord: dict[str, Any] | None = None
    chord_list: list[dict[str, Any]] = []
    for m in data.get("measures", []):
        m_num = int(m["measure"])
        slots = m.get("slots", [])
        prev_slot_midis: set[int] = set()
        prev_was_chord = False

        for s_idx, sl in enumerate(slots):
            if (m_num, s_idx) in chord_map:
                active_chord = dict(chord_map[(m_num, s_idx)])
                chord_list.append({"measure": m_num, "slot": s_idx, **active_chord})

            raw_notes = sl.get("notes", [])
            if not raw_notes:
                prev_slot_midis = set()
                prev_was_chord = False
                continue

            chord_pcs = set(active_chord.get("chord_pcs", [])) if active_chord else set()
            chord_text = str(active_chord["text"]) if active_chord else None

            # Prune weak out-of-key/out-of-chord harmonic bleed
            cleaned: list[dict[str, Any]] = []
            for n in raw_notes:
                pc = int(n["written_midi"]) % 12
                amp = float(n.get("amplitude", 0.5))
                if pc not in diatonic and pc not in chord_pcs and amp < 0.45:
                    continue
                cleaned.append(n)
            if not cleaned:
                cleaned = [max(raw_notes, key=lambda x: float(x.get("amplitude", 0.5)))]

            # Suppress phantom weak resonant re-triggers of an already-ringing chord
            # (keep distinct bass walk notes and strong fresh strums!)
            cur_midis = {int(n["written_midi"]) for n in cleaned}
            max_amp = max(float(n.get("amplitude", 0.5)) for n in cleaned)
            if (
                prev_was_chord
                and cur_midis.issubset(prev_slot_midis)
                and (
                    (len(cleaned) == 1 and max_amp < 0.60)
                    or (len(cleaned) <= 2 and (s_idx % 2 == 1) and max_amp < 0.52)
                )
            ):
                sl["notes"] = []
                prev_was_chord = False
                continue

            # Stabilize multi-note chord strums onto consistent idiomatic open shapes (when in EADGBE)
            # while leaving single-note bass hits and walking basslines 100% untouched.
            if (
                len(cleaned) >= 2
                and tuning_label == "EADGBE"
                and chord_text in OPEN_GUITAR_SHAPES
                and chord_pcs
            ):
                in_chord_count = sum(1 for n in cleaned if (int(n["written_midi"]) % 12) in chord_pcs)
                if in_chord_count >= 2 and in_chord_count >= len(cleaned) - 1:
                    shape = OPEN_GUITAR_SHAPES[chord_text]
                    # Pick 4 core strings on strong beats (downstrums), 3 upper strings on off-beats (upstrums)
                    sorted_strings = sorted(shape.items(), key=lambda kv: -kv[0])  # low string 6 -> high string 1
                    target_pairs = sorted_strings[:4] if (s_idx % 2 == 0) else sorted_strings[-3:]
                    n_str = len(open_midis)
                    capo_semi = int(analysis.get("capo", 0) or 0)
                    stabilized: list[dict[str, Any]] = []
                    for st_num, fr in target_pairs:
                        wm = open_midis[n_str - st_num] + fr
                        sm = wm + capo_semi
                        stabilized.append(
                            {
                                "written_midi": wm,
                                "written_name": midi_to_name(wm),
                                "sounding_midi": sm,
                                "sounding_name": midi_to_name(sm),
                                "amplitude": round(max_amp, 4),
                                "dur_slots": max(int(n.get("dur_slots", 1)) for n in cleaned),
                                "dur_eighths": max(int(n.get("dur_slots", 1)) for n in cleaned),
                                "string": st_num,
                                "fret": fr,
                            }
                        )
                    sl["notes"] = sorted(stabilized, key=lambda x: int(x["written_midi"]))
                    prev_slot_midis = {int(n["written_midi"]) for n in sl["notes"]}
                    prev_was_chord = True
                    continue

            assigned = _assign_strum_slot_frets(
                cleaned,
                open_midis=open_midis,
                chord_text=chord_text,
                tuning_label=tuning_label,
                max_fret=max_fret,
                max_poly=5,
            )
            sl["notes"] = assigned
            prev_slot_midis = {int(n["written_midi"]) for n in assigned}
            prev_was_chord = len(assigned) >= 2

        # Clamp each strum slot's dur_slots to the gap before the next occupied slot
        # (a fresh strum physically stops and re-strikes the strings).
        occ_indices = [i for i, sl in enumerate(slots) if sl.get("notes")]
        for k, idx_i in enumerate(occ_indices):
            nxt_i = occ_indices[k + 1] if (k + 1) < len(occ_indices) else len(slots)
            gap = max(1, nxt_i - idx_i)
            for n in slots[idx_i]["notes"]:
                d_cur = int(n.get("dur_slots", n.get("dur_eighths", 1)) or 1)
                n["dur_slots"] = min(d_cur, gap)
                n["dur_eighths"] = n["dur_slots"]

    data["chords"] = chord_list
    analysis["style"] = "strum"
    return data
