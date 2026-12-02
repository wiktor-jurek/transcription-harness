"""Content fingerprints for rendered and verified score artifacts."""

import hashlib
from pathlib import Path


def fingerprint(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def score_inputs(bundle: Path) -> dict[str, str | None]:
    return {
        "xml": fingerprint(bundle / "score" / f"{bundle.name}.musicxml"),
        "quantized": fingerprint(bundle / "extracted" / "quantized_measures.json"),
        "patches": fingerprint(bundle / "score" / "patches.json"),
    }


def rendered_outputs(bundle: Path) -> dict[str, str | None]:
    return {
        "mscz": fingerprint(bundle / "score" / f"{bundle.name}.mscz"),
        "midi": fingerprint(bundle / "renders" / f"{bundle.name}_rendered.mid"),
        "wav": fingerprint(bundle / "renders" / f"{bundle.name}_rendered.wav"),
    }


def build_evidence(bundle: Path) -> dict[str, str | None]:
    """Inputs the current MusicXML was built from, plus the MusicXML itself."""
    return {
        "quantized": fingerprint(bundle / "extracted" / "quantized_measures.json"),
        "patches": fingerprint(bundle / "score" / "patches.json"),
        "xml": fingerprint(bundle / "score" / f"{bundle.name}.musicxml"),
    }


def render_evidence(bundle: Path) -> dict:
    return {"inputs": score_inputs(bundle), "outputs": rendered_outputs(bundle)}


def preflight_inputs(bundle: Path, manifest: dict) -> dict:
    """Everything the Stage 2.5 pre-engrave verdict depends on."""
    mus = manifest.get("musical") or {}
    return {
        "quantized": fingerprint(bundle / "extracted" / "quantized_measures.json"),
        "patches": fingerprint(bundle / "score" / "patches.json"),
        "provenance": dict(sorted((manifest.get("provenance") or {}).items())),
        "style": mus.get("style"),
        "layout": mus.get("layout"),
    }


def preflight_is_current(bundle: Path, manifest: dict, record: dict | None) -> bool:
    return bool(record) and record.get("inputs") == preflight_inputs(bundle, manifest)


def audition_evidence(bundle: Path) -> dict | None:
    """Fingerprints an audition record is bound to; None when there is nothing current to audition."""
    opening = fingerprint(bundle / "renders" / f"{bundle.name}_opening_ab.mp3")
    report = fingerprint(bundle / "renders" / "verification_report.json")
    if not opening or not report:
        return None
    return {
        "opening_sha256": opening,
        "overlay_sha256": fingerprint(bundle / "renders" / f"{bundle.name}_opening_ab.png"),
        "verification_sha256": report,
    }


def review_evidence(bundle: Path) -> dict:
    """What a score_review.json verdict was computed from."""
    return {
        "score_inputs": score_inputs(bundle),
        "verification_sha256": fingerprint(bundle / "renders" / "verification_report.json"),
    }


def review_is_current(bundle: Path, review: dict | None) -> bool:
    return bool(review) and review.get("evidence") == review_evidence(bundle)


def audition_is_current(bundle: Path, stored: dict | None) -> bool:
    current = audition_evidence(bundle)
    return bool(current and stored) and all(
        stored.get(k) == current[k] for k in ("opening_sha256", "verification_sha256")
    )


def verification_is_current(bundle: Path, report: dict) -> bool:
    evidence = report.get("evidence") or {}
    source = evidence.get("source")
    return (
        source is not None
        and evidence.get("render") == render_evidence(bundle)
        and evidence.get("source_sha256") == fingerprint(bundle / source)
        and evidence.get("mix_sha256") == fingerprint(bundle / "audio" / "full_44k_mono.wav")
    )
