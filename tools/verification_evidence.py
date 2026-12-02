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


def render_evidence(bundle: Path) -> dict:
    return {"inputs": score_inputs(bundle), "outputs": rendered_outputs(bundle)}


def verification_is_current(bundle: Path, report: dict) -> bool:
    evidence = report.get("evidence") or {}
    source = evidence.get("source")
    return (
        source is not None
        and evidence.get("render") == render_evidence(bundle)
        and evidence.get("source_sha256") == fingerprint(bundle / source)
        and evidence.get("mix_sha256") == fingerprint(bundle / "audio" / "full_44k_mono.wav")
    )
