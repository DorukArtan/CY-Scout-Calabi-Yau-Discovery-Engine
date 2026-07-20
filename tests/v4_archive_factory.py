from __future__ import annotations

import hashlib
import io
import json
import warnings
import zipfile
from pathlib import Path

import numpy as np


def _npz_bytes(**arrays: np.ndarray) -> bytes:
    output = io.BytesIO()
    np.savez(output, **arrays)
    return output.getvalue()


def _preprocessing() -> dict[str, object]:
    return {
        "artifact_version": 4,
        "architecture": {
            "hidden_width": 192,
            "message_rounds": 4,
            "dropout": 0.2,
            "max_degree": 5,
        },
        "ensemble_seeds": [42, 314, 2718],
        "h11_classes": list(range(1, 18)),
        "h21_classes": list(range(15, 79)),
        "matrix_spec": {
            "max_rows": 12,
            "max_cols": 15,
            "max_rank": 12,
            "max_degree": 5,
        },
        "numeric_sigma": 1.5,
        "pair_bonus": np.zeros((17, 64), dtype=np.float32).tolist(),
        "prediction_notice": "Empirical ensemble estimate; not mathematical certainty.",
        "selected_blend_config": {
            "neighbor_count": 5,
            "ordinal_weight": 0.5,
            "regression_weight": 0.25,
            "knn_weight": 0.25,
            "pair_weight": 0.3,
        },
    }


def _inference_reference() -> dict[str, np.ndarray]:
    return {
        "train_embeddings": np.arange(576, dtype=np.float32).reshape(3, 192),
        "train_h21_indices": np.asarray([0, 31, 63], dtype=np.int64),
        "train_sample_weights": np.asarray([1.0, 2.0, 3.0], dtype=np.float32),
        "embedding_scaler_mean": np.zeros(192, dtype=np.float64),
        "embedding_scaler_scale": np.ones(192, dtype=np.float64),
    }


def _landscape() -> dict[str, np.ndarray]:
    return {
        "reference_embeddings": np.zeros((3, 192), dtype=np.float32),
        "reference_coordinates_3d": np.zeros((3, 3), dtype=np.float32),
        "reference_group_ids": np.asarray([1, 2, 3], dtype=np.int64),
        "pca_components": np.zeros((3, 192), dtype=np.float32),
        "pca_mean": np.zeros(192, dtype=np.float32),
        "pca_explained_variance_ratio": np.asarray([0.5, 0.3, 0.2], dtype=np.float32),
        "different_group_distances": np.ones(3, dtype=np.float32),
    }


def _member_bytes(mutation: str | None) -> dict[str, bytes]:
    preprocessing = _preprocessing()
    inference_reference = _inference_reference()
    landscape = _landscape()

    if mutation == "seed_payload_misalignment":
        preprocessing["ensemble_seeds"] = [314, 42, 2718]
    elif mutation == "architecture_type":
        preprocessing["architecture"] = "not-an-object"
    elif mutation == "architecture_range":
        preprocessing["architecture"] = {**preprocessing["architecture"], "hidden_width": 191}
    elif mutation == "class_order":
        preprocessing["h11_classes"] = [2, 1, *range(3, 18)]
    elif mutation == "class_duplicate":
        preprocessing["h21_classes"] = [15, 15, *range(17, 79)]
    elif mutation == "matrix_bounds":
        preprocessing["matrix_spec"] = {**preprocessing["matrix_spec"], "max_rows": 13}
    elif mutation == "numeric_sigma":
        preprocessing["numeric_sigma"] = 1.6
    elif mutation == "pair_bonus_shape":
        preprocessing["pair_bonus"] = np.zeros((16, 64), dtype=np.float32).tolist()
    elif mutation == "ragged_pair_bonus":
        preprocessing["pair_bonus"] = [[0.0], [0.0, 1.0]]
    elif mutation == "missing_npz_array":
        del inference_reference["train_sample_weights"]
    elif mutation == "embedding_width":
        inference_reference["train_embeddings"] = np.zeros((3, 191), dtype=np.float32)
    elif mutation == "class_index":
        inference_reference["train_h21_indices"] = np.asarray([0, 31, 64], dtype=np.int64)
    elif mutation == "negative_weight":
        inference_reference["train_sample_weights"] = np.asarray([-1.0, 2.0, 3.0])
    elif mutation == "nonfinite_weight":
        inference_reference["train_sample_weights"] = np.asarray([np.nan, 2.0, 3.0])
    elif mutation == "zero_scaler_scale":
        inference_reference["embedding_scaler_scale"][0] = 0.0
    elif mutation == "pca_shape":
        landscape["pca_components"] = np.zeros((2, 192), dtype=np.float32)
    elif mutation == "missing_landscape_reference":
        del landscape["reference_coordinates_3d"]
    elif mutation == "reference_shape":
        landscape["different_group_distances"] = np.ones(2, dtype=np.float32)
    elif mutation == "negative_reference_distance":
        landscape["different_group_distances"][0] = -1.0
    elif mutation == "nonfinite_values":
        landscape["pca_mean"][0] = np.inf

    return {
        "inference_reference.npz": _npz_bytes(**inference_reference),
        "landscape.npz": _npz_bytes(**landscape),
        "preprocessing.json": json.dumps(preprocessing, sort_keys=True).encode("utf-8"),
        "reference_records.jsonl": b'{"cicy_id": "synthetic"}\n',
        "model_state_seed_42.pt": b"synthetic state 42",
        "model_state_seed_314.pt": b"synthetic state 314",
        "model_state_seed_2718.pt": b"synthetic state 2718",
    }


V4_INFERENCE_MEMBER_BYTES = {
    name: payload
    for name, payload in _member_bytes(None).items()
    if name not in {"landscape.npz", "reference_records.jsonl"}
}


def write_v4_archive(
    path: Path,
    *,
    mutation: str | None = None,
    include_landscape: bool = True,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    member_bytes = _member_bytes(mutation)
    if not include_landscape:
        member_bytes.pop("landscape.npz")
        member_bytes.pop("reference_records.jsonl")
    checksums = {
        name: hashlib.sha256(payload).hexdigest() for name, payload in member_bytes.items()
    }
    manifest: object = {
        "artifact_version": 4,
        "artifact_type": "cy_scout_multitask_ensemble_landscape",
        "ensemble_seeds": [42, 314, 2718],
        "model_payloads": [
            "model_state_seed_42.pt",
            "model_state_seed_314.pt",
            "model_state_seed_2718.pt",
        ],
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
        elif mutation == "manifest_seed_payload_misalignment":
            manifest["model_payloads"] = [
                "model_state_seed_314.pt",
                "model_state_seed_42.pt",
                "model_state_seed_2718.pt",
            ]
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
