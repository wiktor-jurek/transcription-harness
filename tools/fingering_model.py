#!/usr/bin/env python3
"""Neural fingering prior: Fretting-Transformer-style T5 (open-fret-tab) -> per-note string/fret log-probs.

Hybrid "neural proposal + constrained solver" design:
  1. The note stream is encoded as the model expects
     (``CAPO_c TUNING_<concert high->low> NO_<p> ... TS_<ticks> ... NF_<p>``, 480 ticks/beat).
  2. MIDI-anchored greedy decoding emits exactly one ``TAB_<string>_<fret>`` per note-on, restricted to
     fingerings that produce that pitch and to distinct strings within a chord (the model can't hallucinate
     wrong notes or same-string collisions).
  3. At each note, the log-probabilities over its legal fingerings are recorded and returned. The harness's
     Viterbi optimiser (playability, sustain, video evidence) adds them as a cost, so the final TAB stays
     physically valid while inheriting the model's sense of idiomatic shapes.

Model: https://huggingface.co/mylonasc/open-fret-tab (MIT code; third-party small T5 inspired by
Hamberger et al. 2025, arXiv:2506.14223; training-data rights unestablished -> personal use, weights are
downloaded at runtime and never vendored). Optional: requires ``transformers`` (extra ``fingering``).
Everything degrades to ``None`` when unavailable so extraction never fails because of it.
"""

from __future__ import annotations

import bisect
import contextlib
import io
import re
from functools import lru_cache
from typing import Any

MODEL_ID = "mylonasc/open-fret-tab"
# Pinned Hugging Face commit: a moved `main` branch must not silently change fingerings.
# Bump deliberately (and re-run `th benchmark --compare`) when adopting a new checkpoint.
MODEL_REVISION = "b8edf84f4b76a8bc03bc1d78255c77364fba72eb"
TICKS_PER_BEAT = 480
_TAB_RE = re.compile(r"^TAB_(\d+)_(\d+)$")


@lru_cache(maxsize=1)
def load_fingering_model(model_id: str = MODEL_ID) -> tuple[Any, Any] | None:
    """(tokenizer, model) or None when transformers / the checkpoint are unavailable."""
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            from transformers import AutoTokenizer, T5ForConditionalGeneration

            revision = MODEL_REVISION if model_id == MODEL_ID else None
            tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
            model = T5ForConditionalGeneration.from_pretrained(model_id, revision=revision)
        model.eval()
        return tok, model
    except Exception:
        return None


def build_source_tokens(
    onsets: list[tuple[int, list[tuple[int, int]]]],
    open_strings_low_to_high: list[int],
    capo: int,
    ts_values: list[int],
) -> tuple[list[str], list[tuple[int, int]]]:
    """Encode ``[(tick, [(concert_pitch, dur_ticks), ...]), ...]`` as model source tokens.

    Returns ``(tokens, note_order)`` where ``note_order`` lists ``(onset_index, note_index)`` in the order
    the NO_ tokens appear (= the order the decoder emits TAB tokens).
    """
    tuning = "TUNING_" + "_".join(str(p) for p in reversed(open_strings_low_to_high))
    events: list[tuple[int, int, str, tuple[int, int] | None]] = []  # (tick, order, token, note_ref)
    for oi, (tick, notes) in enumerate(onsets):
        # high -> low within a chord (TAB string 1 = highest), deterministic
        for ni in sorted(range(len(notes)), key=lambda k: -notes[k][0]):
            pitch, dur = notes[ni]
            events.append((tick, 1, f"NO_{pitch}", (oi, ni)))
            events.append((tick + max(1, dur), 0, f"NF_{pitch}", None))
    events.sort(key=lambda e: (e[0], e[1]))
    tokens = [f"CAPO_{capo}", tuning]
    order: list[tuple[int, int]] = []
    cur = 0
    for tick, _, tok, ref in events:
        if tick > cur:
            tokens.append(f"TS_{_nearest(ts_values, tick - cur)}")
            cur = tick
        tokens.append(tok)
        if ref is not None:
            order.append(ref)
    return tokens, order


def _nearest(values: list[int], x: int) -> int:
    i = bisect.bisect_left(values, x)
    cands = [values[j] for j in (i - 1, i) if 0 <= j < len(values)]
    return min(cands, key=lambda v: abs(v - x))


def _assignable(
    pitches: list[int], used: set[int], open_high_to_low: list[int], capo: int, tab_ids: dict[tuple[int, int], int]
) -> bool:
    """Can the remaining chord pitches still go on distinct unused strings?"""
    if not pitches:
        return True
    p = pitches[0]
    for s in range(1, len(open_high_to_low) + 1):
        f = p - capo - open_high_to_low[s - 1]
        if s not in used and f >= 0 and (s, f) in tab_ids and _assignable(pitches[1:], used | {s}, open_high_to_low, capo, tab_ids):
            return True
    return False


def _anchored_decode(tok: Any, model: Any, tokens: list[str], open_high_to_low: list[int], capo: int) -> list[dict[tuple[int, int], float]]:
    """Greedy MIDI-anchored decoding; returns per-NO_ token log-probs over its legal (string, fret)s."""
    import torch

    vocab = tok.get_vocab()
    tab_ids: dict[tuple[int, int], int] = {}
    for t, i in vocab.items():
        m = _TAB_RE.match(t)
        if m:
            tab_ids[(int(m.group(1)), int(m.group(2)))] = i
    eos = tok.eos_token
    src = tokens + [eos]
    ids = torch.tensor([[vocab[t] for t in src]])
    start = model.generation_config.decoder_start_token_id
    if start is None:
        start = model.config.decoder_start_token_id or 0
    out: list[dict[tuple[int, int], float]] = []
    with torch.inference_mode():
        enc = model.get_encoder()(input_ids=ids).last_hidden_state
        prefix = [int(start)]
        chord_used: set[int] = set()
        # Pitches still to come in the current onset group (for distinct-string feasibility lookahead).
        groups: list[list[int]] = [[]]
        for t in tokens[2:]:
            if t.startswith("TS_"):
                groups.append([])
            elif t.startswith("NO_"):
                groups[-1].append(int(t[3:]))
        g_idx, k_in_group = 0, 0
        for t in tokens[2:]:
            if t.startswith("TS_"):
                prefix.append(vocab[t])
                chord_used = set()
                g_idx, k_in_group = g_idx + 1, 0
                continue
            if t.startswith("NF_"):
                continue
            pitch = int(t[3:])
            rest = groups[g_idx][k_in_group + 1 :]
            k_in_group += 1
            legal = {
                (s, pitch - capo - open_high_to_low[s - 1]): tab_ids.get((s, pitch - capo - open_high_to_low[s - 1]))
                for s in range(1, len(open_high_to_low) + 1)
                if 0 <= pitch - capo - open_high_to_low[s - 1] and s not in chord_used
            }
            legal = {
                k: v
                for k, v in legal.items()
                if v is not None and _assignable(rest, chord_used | {k[0]}, open_high_to_low, capo, tab_ids)
            }
            if not legal:
                out.append({})
                continue
            logits = model(encoder_outputs=(enc,), decoder_input_ids=torch.tensor([prefix])).logits[0, -1]
            keys = list(legal)
            sel = torch.log_softmax(logits[[legal[k] for k in keys]], dim=-1).tolist()
            dist = dict(zip(keys, sel))
            best = max(dist, key=dist.get)
            out.append(dist)
            prefix.append(legal[best])
            chord_used.add(best[0])
    return out


# Tunings the Fretting-Transformer recipe trains on (standard, half/whole step down, drop D), low -> high.
TRUSTED_TUNINGS = {
    (40, 45, 50, 55, 59, 64),
    (39, 44, 49, 54, 58, 63),
    (38, 43, 48, 53, 57, 62),
    (38, 45, 50, 55, 59, 64),
}


def tuning_is_trusted(open_strings_low_to_high: list[int]) -> bool:
    return tuple(int(p) for p in open_strings_low_to_high) in TRUSTED_TUNINGS


def fingering_logprobs(
    slot_notes: list[list[dict[str, Any]]],
    open_strings_low_to_high: list[int],
    capo: int,
    slots_per_beat: int,
    chunk_onsets: int = 40,
) -> list[dict[int, dict[tuple[int, int], float]]] | None:
    """Per slot: ``{written_midi: {(string, fret): log_prob}}`` from the neural fingering model, or None."""
    loaded = load_fingering_model()
    if loaded is None:
        return None
    tok, model = loaded
    vocab = tok.get_vocab()
    tuning_tok = "TUNING_" + "_".join(str(p) for p in reversed(open_strings_low_to_high))
    if tuning_tok not in vocab or f"CAPO_{capo}" not in vocab:
        return None
    ts_values = sorted(int(k[3:]) for k in vocab if re.fullmatch(r"TS_\d+", k))
    ticks_per_slot = TICKS_PER_BEAT // max(1, slots_per_beat)
    active = [(g, notes) for g, notes in enumerate(slot_notes) if notes]
    result: list[dict[int, dict[tuple[int, int], float]]] = [{} for _ in slot_notes]
    open_high_to_low = list(reversed(open_strings_low_to_high))
    for c0 in range(0, len(active), chunk_onsets):
        chunk = active[c0 : c0 + chunk_onsets]
        base = chunk[0][0]
        onsets = [
            (
                (g - base) * ticks_per_slot,
                [
                    (int(n["written_midi"]) + capo, max(1, int(n.get("dur_slots", 1))) * ticks_per_slot)
                    for n in notes
                ],
            )
            for g, notes in chunk
        ]
        tokens, order = build_source_tokens(onsets, open_strings_low_to_high, capo, ts_values)
        if len(tokens) + 1 > 512:
            return None
        try:
            dists = _anchored_decode(tok, model, tokens, open_high_to_low, capo)
        except Exception:
            return None
        for (oi, ni), dist in zip(order, dists):
            g, notes = chunk[oi]
            result[g][int(notes[ni]["written_midi"])] = dist
    return result


def fingering_regret(dist: dict[tuple[int, int], float], string_num: int, fret: int, floor: float = -8.0) -> float:
    """Non-negative cost: how much less likely this fingering is than the model's favourite."""
    if not dist:
        return 0.0
    best = max(dist.values())
    lp = dist.get((string_num, fret), floor)
    return max(0.0, min(best - max(lp, floor), -floor))


__all__ = ["MODEL_ID", "TRUSTED_TUNINGS", "tuning_is_trusted", "fingering_logprobs", "fingering_regret", "build_source_tokens", "load_fingering_model"]
