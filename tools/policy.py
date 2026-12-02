#!/usr/bin/env python3
"""Single source of truth for delivery policy: thresholds, verdict vocabulary, fact provenance,
and blocker remediation.

`review_score.py`, `cli.py` (`th status` / `th ship`) and the MCP server all import from here.
Skills and docs describe the workflow but must not restate these numbers; they point at
`th status` / `th ship`, which apply them.
"""

from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# Thresholds
# ---------------------------------------------------------------------------

SHIP_THRESHOLD = 85.0
"""Rubric score at which polishing stops early (with zero high-severity findings)."""

CRITIC_MIN = 75.0
"""Hard delivery floor. Nothing below this ships, whatever the stop reason."""

MAX_PASSES = 2
"""Polish passes allowed after the baseline review."""

MIN_GAIN = 3.0
"""A polish pass gaining fewer rubric points than this ends polishing."""

TOP_ACTIONS = 5
"""Maximum prioritized actions surfaced per review pass."""

MIN_ONSET_SIMILARITY = 0.50
MAX_GRID_ONSET_COLLISIONS = 0.25
"""Melody onsets sharing a grid slot above this fraction: the grid is a metrical level too slow."""
"""Below this mean onset similarity, groove/grid is out of phase: blocks delivery (see onset_gap_is_timbre)."""

GRID_FIT_SLOT_TOL = 0.25
"""A detected onset within this fraction of a slot of its grid slot counts as on the grid."""

GRID_FIT_MIN_ON_GRID = 0.85
"""With at least this fraction of onsets on the grid (and pitch-exact intact), low onset similarity is timbre."""

MIN_PITCH_EXACT_FOR_TIMBRE = 0.75
"""Pitch-exact similarity needed before a low onset score may be put down to attack timbre."""

MAX_DTW_LINEAR_GAP = 0.14
"""Above this, DTW is hiding tempo drift or an interior restart: blocks delivery."""

MAX_HIGH_FINDINGS_AT_STOP = 1
"""When polishing stops (budget or diminishing returns), more high findings than this block delivery."""

MIN_AUDITION_NOTE_CHARS = 20
"""Audition records must say what was checked; one-word attestations are rejected."""

# ---------------------------------------------------------------------------
# Verdicts
# ---------------------------------------------------------------------------

IMPROVE = "improve"
SHIP = "ship"
STOP_BUDGET = "stop_budget"
STOP_DIMINISHING = "stop_diminishing_returns"
REARRANGE = "rearrange"
BLOCK_REEXTRACT = "block_reextract"
NEEDS_AUDITION = "needs_audition"

REVIEW_VERDICTS = {IMPROVE, SHIP, STOP_BUDGET, STOP_DIMINISHING, REARRANGE, BLOCK_REEXTRACT, NEEDS_AUDITION}
DELIVERABLE_VERDICTS = {SHIP, STOP_BUDGET, STOP_DIMINISHING}
"""Verdicts that end polishing with a deliverable score (still subject to CRITIC_MIN and audition)."""
BLOCKING_VERDICTS = {REARRANGE, BLOCK_REEXTRACT}

# Pre-engrave (Stage 2.5) verdicts
PROCEED = "proceed"
WARN = "warn"
PREFLIGHT_VERDICTS = {PROCEED, WARN, REARRANGE, BLOCK_REEXTRACT}

AUDITION_BY = ("agent", "human", "visual_fallback")

# ---------------------------------------------------------------------------
# Fact provenance (manifest.json["provenance"])
# ---------------------------------------------------------------------------

USER_INTAKE = "user_intake"          # the user stated it
DEFAULT = "default"                  # nobody stated it; a tool default filled it in
UNKNOWN = "unknown"                  # the user explicitly said they don't know
AUDIO_ESTIMATED = "audio_estimated"  # a tool estimated it from the recording
AGENT_OVERRIDE = "agent_override"    # the agent chose it after weighing evidence
AUDIO_VERIFIED = "audio_verified"
VIDEO_VERIFIED = "video_verified"

CONFIRMED_PROVENANCE = {USER_INTAKE, AUDIO_VERIFIED, VIDEO_VERIFIED}
UNCONFIRMED_PROVENANCE = {DEFAULT, UNKNOWN, AUDIO_ESTIMATED}
"""Facts with these provenances may be overridden by audio/video evidence without asking."""

INTAKE_FACTS = ("instrument", "mix_type", "meter", "key_written", "tuning", "capo")
"""Musical facts whose provenance is tracked from intake onward."""


def is_confirmed(manifest: dict[str, Any], fact: str) -> bool:
    return (manifest.get("provenance") or {}).get(fact) in CONFIRMED_PROVENANCE


FRETTED_ONLY_FACTS = {"tuning", "capo"}
FRETTED_LAYOUTS = {"guitar-linked-tab", "guitar-standard", "guitar-tab", "bass-tab"}


def unconfirmed_facts(manifest: dict[str, Any]) -> list[str]:
    """Intake facts that were defaulted, unknown, or only estimated (excludes agent overrides)."""
    prov = manifest.get("provenance") or {}
    fretted = str((manifest.get("musical") or {}).get("layout") or "") in FRETTED_LAYOUTS
    return [
        f for f in INTAKE_FACTS
        if prov.get(f, DEFAULT) in UNCONFIRMED_PROVENANCE and (fretted or f not in FRETTED_ONLY_FACTS)
    ]


# ---------------------------------------------------------------------------
# Stop gate
# ---------------------------------------------------------------------------


def _gate(verdict: str, should_stop: bool, stop_reason: str | None, used: int, max_passes: int, message: str) -> dict[str, Any]:
    return {
        "verdict": verdict,
        "should_stop": should_stop,
        "stop_reason": stop_reason,
        "passes_used": used,
        "max_passes": max_passes,
        "passes_remaining": max(0, max_passes - used),
        "message": message,
    }


def evaluate_stop_gate(
    total_score: float,
    high_count: int,
    medium_count: int,
    has_hard_failure: bool,
    refinement_passes_used: int,
    max_passes: int = MAX_PASSES,
    delta_from_previous: float | None = None,
    ship_threshold: float = SHIP_THRESHOLD,
    min_gain: float = MIN_GAIN,
    has_unplayable_clutter: bool = False,
    upstream_blockers: list[str] | None = None,
) -> dict[str, Any]:
    """Deterministic anti-spiral stop decision (before the audition requirement is applied)."""
    used = refinement_passes_used
    remaining = max(0, max_passes - used)

    if upstream_blockers:
        return _gate(
            BLOCK_REEXTRACT, True, "upstream_blocker", used, max_passes,
            f"STOP & BLOCK (UPSTREAM) — {', '.join(sorted(set(upstream_blockers)))}: the deliverable is wrong "
            "regardless of bar-level polish. Fix extraction inputs before shipping.",
        )
    if has_unplayable_clutter:
        return _gate(
            REARRANGE, False, "unplayable_rearrange_required", used, max_passes,
            "BLOCK (UNPLAYABLE) — Systemic rhythmic/sight-reading clutter cannot be fixed by single-note patches. "
            "Rebuild with `th build <bundle> --style strum` (strummy rhythm guitar) or re-extract with `--subdivision 8`.",
        )
    if has_hard_failure:
        if used < max_passes:
            return _gate(
                IMPROVE, False, None, used, max_passes,
                f"IMPROVE — Hard MusicXML/MIDI verification failure must be resolved ({remaining} polish pass(es) remaining).",
            )
        return _gate(
            BLOCK_REEXTRACT, True, "verification_failed", used, max_passes,
            "Resolve the failed MusicXML or MIDI verification before delivery.",
        )
    if total_score >= ship_threshold and high_count == 0:
        return _gate(
            SHIP, True, "threshold_met", used, max_passes,
            f"STOP (SHIP) — Rubric score {total_score:.1f}/100 meets threshold (>= {ship_threshold:.0f}) "
            "with 0 high-severity issues.",
        )

    low_quality = total_score < CRITIC_MIN or high_count > MAX_HIGH_FINDINGS_AT_STOP
    if used >= max_passes:
        if low_quality:
            return _gate(
                BLOCK_REEXTRACT, True, "max_passes_reached", used, max_passes,
                f"STOP & BLOCK (LOW QUALITY) — Score {total_score:.1f}/100 ({high_count} high) is below the "
                f"{CRITIC_MIN:.0f}-point delivery floor after {used}/{max_passes} polish passes. Fix upstream "
                "extraction (take trim, tempo/grid, meter, key, or backend).",
            )
        return _gate(
            STOP_BUDGET, True, "max_passes_reached", used, max_passes,
            f"STOP (BUDGET) — {used}/{max_passes} polish passes completed. Deliver with remaining notes.",
        )
    if delta_from_previous is not None and delta_from_previous < min_gain:
        if low_quality:
            return _gate(
                BLOCK_REEXTRACT, True, "diminishing_returns", used, max_passes,
                f"STOP & BLOCK (LOW QUALITY) — Last pass gained {delta_from_previous:+.1f} pts at {total_score:.1f}/100 "
                f"({high_count} high). Patching cannot fix upstream extraction issues; re-extract.",
            )
        return _gate(
            STOP_DIMINISHING, True, "diminishing_returns", used, max_passes,
            f"STOP (DIMINISHING RETURNS) — Last pass gained {delta_from_previous:+.1f} pts "
            f"(< +{min_gain:.1f}). Further tweaks risk over-fitting; deliver as-is.",
        )
    if high_count == 0 and medium_count == 0:
        if total_score < CRITIC_MIN:
            return _gate(
                BLOCK_REEXTRACT, True, "below_critic_threshold", used, max_passes,
                f"STOP & BLOCK — Score {total_score:.1f}/100 is below the {CRITIC_MIN:.0f}-point delivery floor.",
            )
        return _gate(
            SHIP, True, "only_low_severity", used, max_passes,
            f"STOP (SHIP) — Score {total_score:.1f}/100 has only low-severity notes left.",
        )
    return _gate(
        IMPROVE, False, None, used, max_passes,
        f"IMPROVE — Score {total_score:.1f}/100 ({high_count} high, {medium_count} medium). "
        f"Fix the top actions via `th patch <bundle> try-patch` ({remaining} polish pass(es) remaining).",
    )


def apply_delivery_requirements(gate: dict[str, Any], total_score: float, opening_auditioned: bool) -> dict[str, Any]:
    """Apply the hard delivery floor and the audition requirement to any deliverable verdict."""
    if gate.get("verdict") not in DELIVERABLE_VERDICTS:
        return gate
    if total_score < CRITIC_MIN:
        gate.update(
            verdict=BLOCK_REEXTRACT,
            stop_reason="below_critic_threshold",
            message=f"Score {total_score:.1f} is below the {CRITIC_MIN:.0f}-point delivery floor.",
        )
    elif not opening_auditioned:
        gate.update(
            verdict=NEEDS_AUDITION,
            stop_reason="opening_not_auditioned",
            should_stop=True,
            message=(
                "Audition renders/<slug>_opening_ab.mp3 (or inspect renders/<slug>_opening_ab.png) and record it "
                "with `th review <bundle> --auditioned-by agent|human|visual_fallback --audition-notes \"...\"`."
            ),
        )
    return gate


def onset_gap_is_timbre(verification_report: dict[str, Any] | None) -> bool:
    """True when low rendered-vs-original onset similarity is explained by attack timbre, not timing.

    The rendered onset envelope compares a SoundFont attack with the real one, so a soft-attack source
    (breathy flute, bowed strings, synthesized tones) scores low even when every note is on time. The
    renderer-independent check is the extraction itself: detected onsets sitting on their grid slots, with
    the right notes (pitch-exact) and no DTW-masked drift.
    """
    if not verification_report:
        return False
    fit = verification_report.get("grid_fit") or {}
    summary = (verification_report.get("audio_roundtrip") or {}).get("summary") or {}
    on_grid, pe, gap = fit.get("on_grid_fraction"), summary.get("mean_pitch_exact_similarity"), summary.get("dtw_vs_linear_gap")
    return (
        on_grid is not None and float(on_grid) >= GRID_FIT_MIN_ON_GRID
        and pe is not None and float(pe) >= MIN_PITCH_EXACT_FOR_TIMBRE
        and (gap is None or float(gap) <= MAX_DTW_LINEAR_GAP)
    )


def ship_metric_blockers(verification_report: dict[str, Any] | None) -> list[str]:
    """Delivery blockers derived from verification_report.json metrics."""
    if not verification_report:
        return []
    out: list[str] = []
    mxml_status = (verification_report.get("musicxml") or {}).get("status")
    if mxml_status != "pass":
        out.append(f"MusicXML verification status is '{mxml_status}' (must be 'pass').")
    summary = (verification_report.get("audio_roundtrip") or {}).get("summary") or {}
    onset = summary.get("mean_onset_similarity")
    if onset is not None and float(onset) < MIN_ONSET_SIMILARITY and not onset_gap_is_timbre(verification_report):
        out.append(f"mean_onset_similarity={float(onset):.3f} < {MIN_ONSET_SIMILARITY:.2f} minimum.")
    gap = summary.get("dtw_vs_linear_gap")
    if gap is not None and float(gap) > MAX_DTW_LINEAR_GAP:
        out.append(f"dtw_vs_linear_gap={float(gap):.3f} > {MAX_DTW_LINEAR_GAP:.2f} maximum.")
    return out


# ---------------------------------------------------------------------------
# Remediation: blocker code -> concrete commands (with {rel} = transcriptions/<slug>)
# ---------------------------------------------------------------------------

REMEDIATION: dict[str, list[str]] = {
    "strum_shatter": [
        "th build {rel} --style strum",
        "th extract {rel} --subdivision 8",
    ],
    "unreadable_rhythm_clutter": [
        "th build {rel} --style strum",
        "th extract {rel} --subdivision 8 --sixteenth-snap-tol 0.4",
    ],
    "partial_source_coverage": [
        "th extract {rel} --no-neural-beats  # after asking the user whether the dropped part is a false start",
        "th extract {rel} --feel rubato",
    ],
    "section_collapse": [
        "th extract {rel} --no-local-grid",
        "th extract {rel} --override-eighth-sec <sec>  # lock tempo from a known BPM",
    ],
    "low_onset_alignment": [
        "th extract {rel} --pickup-slots <n>  # if the grid phase is off by an anacrusis",
        "th extract {rel} --feel rubato",
        "th extract {rel} --subdivision 16",
    ],
    "tempo_drift_masked_by_dtw": [
        "th extract {rel} --feel rubato",
        "th extract {rel} --no-local-grid",
    ],
    "grid_too_coarse": [
        "th extract {rel} --subdivision 16",
    ],
    "verification_missing": ["th render {rel}", "th verify {rel}"],
    "audio_evidence_missing": ["th render {rel}", "th verify {rel}"],
    "unconfirmed_meter_mismatch": [
        "th extract {rel} --meter {suggested}",
        "th extract {rel} --meter {configured}  # keep it: only after auditioning or asking the user",
    ],
    "ambiguous_meter": ["th extract {rel} --meter <ask the user, or audition the opening>"],
    "unconfirmed_tuning_mismatch": ["th extract {rel} --tuning {suggested}"],
}


USER_DECISION_CODES = frozenset({"ambiguous_meter"})
"""Blockers with no evidence-backed fix: status sets needs_user and never routes around them."""


REMEDIATION_PRIORITY = [
    "unconfirmed_meter_mismatch",
    "ambiguous_meter",
    "unconfirmed_tuning_mismatch",
    "partial_source_coverage",
    "grid_too_coarse",
    "strum_shatter",
    "unreadable_rhythm_clutter",
    "section_collapse",
    "tempo_drift_masked_by_dtw",
    "low_onset_alignment",
    "verification_missing",
    "audio_evidence_missing",
]
"""Root causes first: a wrong meter also produces low onset alignment, so fix the meter before the grid."""


def remediation_for(codes: list[str], rel: str, details: dict[str, Any] | None = None) -> list[str]:
    """Concrete commands for a set of blocker codes; deduplicated, root causes first."""
    details = details or {}
    out: list[str] = []
    rank = {c: i for i, c in enumerate(REMEDIATION_PRIORITY)}
    for code in sorted(dict.fromkeys(codes), key=lambda c: rank.get(c, len(rank))):
        fmt: dict[str, Any] = {"rel": rel, "suggested": "<value>", "configured": "<value>"}
        d = details.get(code)
        if isinstance(d, dict):
            fmt.update({k: v for k, v in d.items() if isinstance(v, (str, int, float))})
        elif d is not None:
            fmt["suggested"] = d
        for tmpl in REMEDIATION.get(code, []):
            try:
                cmd = tmpl.format(**fmt)
            except (KeyError, IndexError):
                cmd = tmpl
            if cmd not in out:
                out.append(cmd)
    return out


# Extraction flags a remediation can set -> (stages.extract_notes.params key, value parser).
_EXTRACT_FLAG_PARAMS: dict[str, tuple[str, Any]] = {
    "--feel": ("feel", str),
    "--subdivision": ("subdivision", int),
    "--meter": ("meter", str),
    "--tuning": ("tuning", str),
    "--pickup-slots": ("pickup_slots", int),
    "--override-eighth-sec": ("override_eighth_sec", float),
}
_EXTRACT_SWITCH_PARAMS: dict[str, tuple[str, Any]] = {"--no-local-grid": ("local_grid", False)}


def remediation_already_applied(cmd: str, extract_params: dict[str, Any] | None) -> bool:
    """True when `cmd` is a `th extract` re-run whose every flag is already in effect.

    Re-running it would reproduce the same extraction, so the state machine would loop on the same blocker.
    """
    import shlex

    if not extract_params:
        return False
    try:
        tokens = shlex.split(cmd.split("  #", 1)[0])
    except ValueError:
        return False
    if len(tokens) < 3 or tokens[1] != "extract" or any("<" in t for t in tokens):
        return False
    flags = tokens[3:]
    if not flags:
        return False
    i = 0
    while i < len(flags):
        flag = flags[i]
        if flag in _EXTRACT_SWITCH_PARAMS:
            key, value = _EXTRACT_SWITCH_PARAMS[flag]
            if extract_params.get(key) != value:
                return False
            i += 1
        elif flag in _EXTRACT_FLAG_PARAMS and i + 1 < len(flags):
            key, parse = _EXTRACT_FLAG_PARAMS[flag]
            try:
                if parse(extract_params.get(key)) != parse(flags[i + 1]):
                    return False
            except (TypeError, ValueError):
                return False
            i += 2
        else:
            return False  # a flag we can't check might change the extraction
    return True
