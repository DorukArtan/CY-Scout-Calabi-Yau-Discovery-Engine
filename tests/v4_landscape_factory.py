from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np


def _reference_records() -> list[dict[str, object]]:
    return [
        {
            "cicy_id": "1",
            "group_id": 10,
            "matrix_shape": [2, 2],
            "h11": 1,
            "h21": 5,
            "euler": -8,
        },
        {
            "cicy_id": "2",
            "group_id": 11,
            "matrix_shape": [3, 2],
            "h11": 1,
            "h21": 5,
            "euler": -8,
        },
        {
            "cicy_id": "3",
            "group_id": 12,
            "matrix_shape": [2, 3],
            "h11": 2,
            "h21": 4,
            "euler": -4,
        },
        {
            "cicy_id": "4",
            "group_id": 13,
            "matrix_shape": [3, 3],
            "h11": 3,
            "h21": 3,
            "euler": 0,
        },
        {
            "cicy_id": "5",
            "group_id": 14,
            "matrix_shape": [4, 2],
            "h11": 4,
            "h21": 2,
            "euler": 4,
        },
        {
            "cicy_id": "6",
            "group_id": 15,
            "matrix_shape": [2, 4],
            "h11": 5,
            "h21": 1,
            "euler": 8,
        },
    ]


def write_v4_landscape_bundle(path: Path, *, mutation: str | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if mutation == "invalid_zip":
        path.write_bytes(b"not a zip archive")
        return path

    records = _reference_records()
    embeddings = np.arange(6 * 192, dtype=np.float32).reshape(6, 192) / 192
    coordinates = embeddings[:, :3].copy()
    group_ids = np.asarray([record["group_id"] for record in records], dtype=np.int64)
    variance = np.asarray([0.30, 0.15, 0.05], dtype=np.float64)
    pca_components = np.zeros((3, 192), dtype=np.float32)
    pca_components[:, :3] = np.eye(3, dtype=np.float32)
    pca_mean = np.zeros(192, dtype=np.float32)

    if mutation == "non_finite":
        coordinates[0, 0] = np.nan
    elif mutation == "wrong_embedding_width":
        embeddings = embeddings[:, :-1]
    elif mutation == "record_count":
        records.pop()
    elif mutation == "duplicate_id":
        records[1]["cicy_id"] = "1"
    elif mutation == "group_mismatch":
        records[0]["group_id"] = 999
    elif mutation == "object_array":
        embeddings = embeddings.astype(object)
    elif mutation == "wrong_pca_components_shape":
        pca_components = pca_components[:, :-1]
    elif mutation == "wrong_pca_mean_shape":
        pca_mean = pca_mean[:-1]
    elif mutation == "non_finite_pca":
        pca_components[0, 0] = np.nan
    elif mutation == "object_pca":
        pca_components = pca_components.astype(object)

    landscape_arrays = {
        "reference_embeddings": embeddings,
        "reference_coordinates_3d": coordinates,
        "reference_group_ids": group_ids,
        "pca_components": pca_components,
        "pca_mean": pca_mean,
        "pca_explained_variance_ratio": variance,
    }
    if mutation == "missing_pca_components":
        landscape_arrays.pop("pca_components")
    elif mutation == "missing_pca_mean":
        landscape_arrays.pop("pca_mean")

    landscape_buffer = io.BytesIO()
    np.savez_compressed(landscape_buffer, **landscape_arrays)
    landscape_bytes = landscape_buffer.getvalue()
    records_bytes = "".join(
        f"{json.dumps(record, sort_keys=True)}\n" for record in records
    ).encode("utf-8")
    manifest = {
        "artifact_version": 4,
        "artifact_type": "cy_scout_multitask_ensemble_landscape",
        "different_group_neighbor_quantiles": {
            "p90": 7.0,
            "p99": 12.0,
        },
        "member_checksums": {
            "landscape.npz": hashlib.sha256(landscape_bytes).hexdigest(),
            "reference_records.jsonl": hashlib.sha256(records_bytes).hexdigest(),
        },
    }

    if mutation == "artifact_version":
        manifest["artifact_version"] = 99
    elif mutation == "artifact_type":
        manifest["artifact_type"] = "unexpected"
    elif mutation == "checksum":
        manifest["member_checksums"]["landscape.npz"] = "0" * 64
    elif mutation == "invalid_neighbor_quantiles":
        manifest["different_group_neighbor_quantiles"] = {
            "p90": 13.0,
            "p99": 12.0,
        }
    elif mutation == "missing_neighbor_quantiles":
        manifest.pop("different_group_neighbor_quantiles")

    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, sort_keys=True))
        if mutation != "missing_member":
            archive.writestr("landscape.npz", landscape_bytes)
        archive.writestr("reference_records.jsonl", records_bytes)
    return path
