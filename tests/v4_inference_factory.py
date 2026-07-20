from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch

from cy_scout.models.v4_network import BipartiteCICYNetV4
from tests.v4_archive_factory import V4_INFERENCE_MEMBER_BYTES

ARCHITECTURE = {
    "hidden_width": 192,
    "message_rounds": 4,
    "dropout": 0.2,
    "max_degree": 5,
}
MATRIX_SPEC = {"max_rows": 12, "max_cols": 15, "max_rank": 12, "max_degree": 5}
H11_CLASSES = list(range(1, 18))
H21_CLASSES = list(range(15, 79))
ENSEMBLE_SEEDS = (42, 314, 2718)


def _checkpoint_bytes(seed: int, mutation: str | None = None) -> bytes:
    torch.manual_seed(seed)
    model = BipartiteCICYNetV4(
        **ARCHITECTURE,
        h11_class_count=len(H11_CLASSES),
        h21_class_count=len(H21_CLASSES),
    )
    checkpoint = {
        "seed": seed,
        "state_dict": model.state_dict(),
        "architecture": ARCHITECTURE,
        "matrix_spec": MATRIX_SPEC,
        "h11_classes": H11_CLASSES,
        "h21_classes": H21_CLASSES,
    }
    if seed == ENSEMBLE_SEEDS[0]:
        if mutation == "checkpoint_seed":
            checkpoint["seed"] = 999
        elif mutation == "checkpoint_architecture":
            checkpoint["architecture"] = {**ARCHITECTURE, "hidden_width": 191}
        elif mutation == "checkpoint_matrix_spec":
            checkpoint["matrix_spec"] = {**MATRIX_SPEC, "max_rows": 11}
        elif mutation == "numpy_scalar_metadata":
            checkpoint["matrix_spec"] = {
                **MATRIX_SPEC,
                "max_rows": np.int64(MATRIX_SPEC["max_rows"]),
            }
        elif mutation == "checkpoint_classes":
            checkpoint["h11_classes"] = list(reversed(H11_CLASSES))
        elif mutation == "checkpoint_state_dict":
            checkpoint["state_dict"] = dict(model.state_dict())
            checkpoint["state_dict"].pop("h11_head.bias")
        elif mutation == "corrupt_checkpoint":
            return b"not a torch checkpoint"

    output = io.BytesIO()
    torch.save(checkpoint, output)
    return output.getvalue()


def write_v4_inference_bundle(path: Path, *, mutation: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    member_bytes = dict(V4_INFERENCE_MEMBER_BYTES)
    for seed in ENSEMBLE_SEEDS:
        member_bytes[f"model_state_seed_{seed}.pt"] = _checkpoint_bytes(seed, mutation)

    manifest = {
        "artifact_version": 4,
        "artifact_type": "cy_scout_multitask_ensemble_landscape",
        "ensemble_seeds": list(ENSEMBLE_SEEDS),
        "model_payloads": [
            f"model_state_seed_{seed}.pt" for seed in ENSEMBLE_SEEDS
        ],
        "member_checksums": {
            name: hashlib.sha256(payload).hexdigest()
            for name, payload in member_bytes.items()
        },
    }
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, sort_keys=True))
        for name, payload in member_bytes.items():
            archive.writestr(name, payload)
    return path
