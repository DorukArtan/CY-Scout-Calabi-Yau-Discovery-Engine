from __future__ import annotations

import hashlib
import json
import warnings
import zipfile
from pathlib import Path


V4_INFERENCE_MEMBER_BYTES = {
    "inference_reference.npz": b"synthetic inference reference",
    "landscape.npz": b"synthetic landscape",
    "preprocessing.json": b'{"feature_count": 192}',
    "reference_records.jsonl": b'{"cicy_id": "synthetic"}\n',
    "model_state_seed_42.pt": b"synthetic state 42",
    "model_state_seed_314.pt": b"synthetic state 314",
    "model_state_seed_2718.pt": b"synthetic state 2718",
}


def write_v4_archive(path: Path, *, mutation: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    member_bytes = dict(V4_INFERENCE_MEMBER_BYTES)
    checksums = {
        name: hashlib.sha256(payload).hexdigest()
        for name, payload in member_bytes.items()
    }
    manifest: object = {
        "artifact_version": 4,
        "artifact_type": "cy_scout_multitask_ensemble_landscape",
        "member_checksums": checksums,
    }

    if mutation == "invalid_utf8":
        manifest_bytes = b"\xff"
    elif mutation == "invalid_json":
        manifest_bytes = b"{"
    else:
        if mutation == "artifact_version":
            manifest["artifact_version"] = 99
        elif mutation == "artifact_version_float":
            manifest["artifact_version"] = 4.0
        elif mutation == "artifact_type":
            manifest["artifact_type"] = "unexpected"
        elif mutation == "missing_checksum":
            del checksums["preprocessing.json"]
        elif mutation == "malformed_checksum":
            checksums["preprocessing.json"] = "not-a-sha256"
        elif mutation == "checksum":
            checksums["preprocessing.json"] = "0" * 64
        manifest_bytes = json.dumps(manifest, sort_keys=True).encode("utf-8")

    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", manifest_bytes)
        for name, payload in member_bytes.items():
            if mutation == "missing_member" and name == "preprocessing.json":
                continue
            archive.writestr(name, payload)
        if mutation == "unsafe_member":
            archive.writestr("../unsafe.txt", b"unsafe")
        if mutation == "duplicate_member":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                archive.writestr("preprocessing.json", member_bytes["preprocessing.json"])
    return path
