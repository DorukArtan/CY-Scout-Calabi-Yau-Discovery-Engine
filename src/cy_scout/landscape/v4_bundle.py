from __future__ import annotations

import hashlib
import io
import json
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from math import isfinite
from pathlib import Path
from types import MappingProxyType
from typing import Any

import numpy as np

ARTIFACT_VERSION = 4
ARTIFACT_TYPE = "cy_scout_multitask_ensemble_landscape"
REQUIRED_MEMBERS = frozenset(
    {"manifest.json", "landscape.npz", "reference_records.jsonl"}
)
REQUIRED_ARRAYS = frozenset(
    {
        "reference_embeddings",
        "reference_coordinates_3d",
        "reference_group_ids",
        "pca_components",
        "pca_mean",
        "pca_explained_variance_ratio",
    }
)


class V4LandscapeCompatibilityError(ValueError):
    """Raised when a V4 landscape artifact violates its declared contract."""


@dataclass(frozen=True)
class V4LandscapeBundle:
    artifact_version: int
    artifact_type: str
    manifest: Mapping[str, Any]
    reference_embeddings: np.ndarray
    reference_coordinates_3d: np.ndarray
    reference_group_ids: np.ndarray
    pca_components: np.ndarray
    pca_mean: np.ndarray
    pca_explained_variance_ratio: np.ndarray
    different_group_neighbor_quantiles: Mapping[str, float] | None
    reference_records: tuple[Mapping[str, Any], ...]


def load_v4_landscape_bundle(path: str | Path) -> V4LandscapeBundle:
    """Validate and load the read-only stage-1 landscape data from a V4 ZIP."""
    bundle_path = Path(path)
    if not bundle_path.is_file():
        raise FileNotFoundError(f"V4 landscape bundle not found: {bundle_path}")

    try:
        with zipfile.ZipFile(bundle_path) as archive:
            _require_members(archive)
            manifest_bytes = archive.read("manifest.json")
            landscape_bytes = archive.read("landscape.npz")
            records_bytes = archive.read("reference_records.jsonl")
    except zipfile.BadZipFile as exc:
        raise V4LandscapeCompatibilityError(
            f"V4 landscape bundle is not a valid ZIP archive: {bundle_path}"
        ) from exc
    except OSError as exc:
        raise V4LandscapeCompatibilityError(
            f"V4 landscape bundle could not be read: {bundle_path}: {exc}"
        ) from exc

    manifest = _parse_manifest(manifest_bytes)
    _validate_manifest(manifest)
    distance_quantiles = _optional_distance_quantiles(manifest)
    _validate_checksum(manifest, "landscape.npz", landscape_bytes)
    _validate_checksum(manifest, "reference_records.jsonl", records_bytes)

    arrays = _load_landscape_arrays(landscape_bytes)
    records = _parse_reference_records(records_bytes)
    _validate_alignment(arrays, records)

    for array in arrays.values():
        array.setflags(write=False)

    frozen_records = tuple(MappingProxyType(record) for record in records)
    return V4LandscapeBundle(
        artifact_version=ARTIFACT_VERSION,
        artifact_type=ARTIFACT_TYPE,
        manifest=MappingProxyType(manifest),
        reference_embeddings=arrays["reference_embeddings"],
        reference_coordinates_3d=arrays["reference_coordinates_3d"],
        reference_group_ids=arrays["reference_group_ids"],
        pca_components=arrays["pca_components"],
        pca_mean=arrays["pca_mean"],
        pca_explained_variance_ratio=arrays["pca_explained_variance_ratio"],
        different_group_neighbor_quantiles=distance_quantiles,
        reference_records=frozen_records,
    )


def _require_members(archive: zipfile.ZipFile) -> None:
    missing = sorted(REQUIRED_MEMBERS.difference(archive.namelist()))
    if missing:
        raise V4LandscapeCompatibilityError(
            "V4 landscape bundle is missing required ZIP member(s): " + ", ".join(missing)
        )


def _parse_manifest(payload: bytes) -> dict[str, Any]:
    try:
        value = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise V4LandscapeCompatibilityError("manifest.json is not valid UTF-8 JSON") from exc
    if not isinstance(value, dict):
        raise V4LandscapeCompatibilityError("manifest.json must contain a JSON object")
    return value


def _validate_manifest(manifest: Mapping[str, Any]) -> None:
    if manifest.get("artifact_version") != ARTIFACT_VERSION:
        raise V4LandscapeCompatibilityError(
            "Unsupported artifact_version: "
            f"{manifest.get('artifact_version')!r}; expected {ARTIFACT_VERSION}"
        )
    if manifest.get("artifact_type") != ARTIFACT_TYPE:
        raise V4LandscapeCompatibilityError(
            "Unsupported artifact_type: "
            f"{manifest.get('artifact_type')!r}; expected {ARTIFACT_TYPE!r}"
        )
    if not isinstance(manifest.get("member_checksums"), dict):
        raise V4LandscapeCompatibilityError("manifest member_checksums must be a JSON object")


def _optional_distance_quantiles(
    manifest: Mapping[str, Any],
) -> Mapping[str, float] | None:
    value = manifest.get("different_group_neighbor_quantiles")
    if value is None:
        return None
    if not isinstance(value, dict) or not {"p90", "p99"}.issubset(value):
        raise V4LandscapeCompatibilityError(
            "different-group neighbor quantiles must contain p90 and p99"
        )
    if any(
        isinstance(value[key], bool) or not isinstance(value[key], (int, float))
        for key in ("p90", "p99")
    ):
        raise V4LandscapeCompatibilityError(
            "different-group neighbor quantiles must be numeric"
        )
    p90 = float(value["p90"])
    p99 = float(value["p99"])
    if not isfinite(p90) or not isfinite(p99) or p90 < 0.0 or p90 > p99:
        raise V4LandscapeCompatibilityError(
            "different-group neighbor quantiles must be finite, non-negative, and ordered"
        )
    return MappingProxyType({"p90": p90, "p99": p99})


def _validate_checksum(manifest: Mapping[str, Any], member: str, payload: bytes) -> None:
    checksums = manifest["member_checksums"]
    expected = checksums.get(member)
    if not isinstance(expected, str) or len(expected) != 64:
        raise V4LandscapeCompatibilityError(
            f"manifest is missing a valid checksum for {member}"
        )
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected.lower():
        raise V4LandscapeCompatibilityError(
            f"checksum mismatch for {member}: expected {expected}, got {actual}"
        )


def _load_landscape_arrays(payload: bytes) -> dict[str, np.ndarray]:
    try:
        with np.load(io.BytesIO(payload), allow_pickle=False) as npz:
            missing = sorted(REQUIRED_ARRAYS.difference(npz.files))
            if missing:
                raise V4LandscapeCompatibilityError(
                    "landscape.npz is missing required array(s): " + ", ".join(missing)
                )
            arrays = {name: np.asarray(npz[name]).copy() for name in REQUIRED_ARRAYS}
    except V4LandscapeCompatibilityError:
        raise
    except ValueError as exc:
        detail = str(exc)
        if "Object arrays cannot be loaded" in detail:
            raise V4LandscapeCompatibilityError(
                "landscape.npz must use pickle-free numeric arrays"
            ) from exc
        raise V4LandscapeCompatibilityError(f"landscape.npz is invalid: {detail}") from exc
    except (OSError, KeyError, zipfile.BadZipFile) as exc:
        raise V4LandscapeCompatibilityError(f"landscape.npz is invalid: {exc}") from exc

    embeddings = arrays["reference_embeddings"]
    coordinates = arrays["reference_coordinates_3d"]
    group_ids = arrays["reference_group_ids"]
    pca_components = arrays["pca_components"]
    pca_mean = arrays["pca_mean"]
    variance = arrays["pca_explained_variance_ratio"]

    if embeddings.ndim != 2 or embeddings.shape[1] != 192:
        raise V4LandscapeCompatibilityError(
            "reference_embeddings must have shape (N, 192); "
            f"got {embeddings.shape}"
        )
    if embeddings.shape[0] == 0:
        raise V4LandscapeCompatibilityError("reference_embeddings must contain records")
    if coordinates.shape != (embeddings.shape[0], 3):
        raise V4LandscapeCompatibilityError(
            "reference_coordinates_3d must have shape (N, 3); "
            f"got {coordinates.shape}"
        )
    if group_ids.shape != (embeddings.shape[0],):
        raise V4LandscapeCompatibilityError(
            "reference_group_ids must have shape (N,); "
            f"got {group_ids.shape}"
        )
    if pca_components.shape != (3, 192):
        raise V4LandscapeCompatibilityError(
            "pca_components must have shape (3, 192); "
            f"got {pca_components.shape}"
        )
    if pca_mean.shape != (192,):
        raise V4LandscapeCompatibilityError(
            f"pca_mean must have shape (192,); got {pca_mean.shape}"
        )
    if variance.shape != (3,):
        raise V4LandscapeCompatibilityError(
            "pca_explained_variance_ratio must have shape (3,); "
            f"got {variance.shape}"
        )

    for name, array in arrays.items():
        if not np.issubdtype(array.dtype, np.number):
            raise V4LandscapeCompatibilityError(f"{name} must be a numeric array")
        if not np.isfinite(array).all():
            raise V4LandscapeCompatibilityError(f"{name} must contain only finite values")
    if not np.issubdtype(group_ids.dtype, np.integer):
        raise V4LandscapeCompatibilityError("reference_group_ids must contain integers")
    return arrays


def _parse_reference_records(payload: bytes) -> list[dict[str, Any]]:
    try:
        text = payload.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise V4LandscapeCompatibilityError(
            "reference_records.jsonl is not valid UTF-8"
        ) from exc

    records = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as exc:
            raise V4LandscapeCompatibilityError(
                f"reference_records.jsonl line {line_number} is not valid JSON"
            ) from exc
        if not isinstance(value, dict):
            raise V4LandscapeCompatibilityError(
                f"reference_records.jsonl line {line_number} must be a JSON object"
            )
        _validate_record(value, line_number)
        records.append(value)
    return records


def _validate_record(record: Mapping[str, Any], line_number: int) -> None:
    cicy_id = record.get("cicy_id")
    if not isinstance(cicy_id, str) or not cicy_id.strip():
        raise V4LandscapeCompatibilityError(
            f"reference record {line_number} must have a nonempty string cicy_id"
        )

    for field in ("group_id", "h11", "h21", "euler"):
        if not _is_plain_integer(record.get(field)):
            raise V4LandscapeCompatibilityError(
                f"reference record {line_number} field {field} must be an integer"
            )
    if record["h11"] < 0 or record["h21"] < 0:
        raise V4LandscapeCompatibilityError(
            f"reference record {line_number} Hodge values must be nonnegative"
        )

    shape = record.get("matrix_shape")
    if (
        not isinstance(shape, list)
        or len(shape) != 2
        or any(not _is_plain_integer(value) or value <= 0 for value in shape)
    ):
        raise V4LandscapeCompatibilityError(
            f"reference record {line_number} matrix_shape must contain two positive integers"
        )


def _validate_alignment(
    arrays: Mapping[str, np.ndarray], records: list[dict[str, Any]]
) -> None:
    expected_count = arrays["reference_embeddings"].shape[0]
    if len(records) != expected_count:
        raise V4LandscapeCompatibilityError(
            "reference record count does not match landscape arrays: "
            f"{len(records)} != {expected_count}"
        )

    ids = [record["cicy_id"] for record in records]
    if len(set(ids)) != len(ids):
        raise V4LandscapeCompatibilityError("reference record cicy_id values must be unique")

    expected_groups = arrays["reference_group_ids"].astype(np.int64, copy=False)
    record_groups = np.asarray([record["group_id"] for record in records], dtype=np.int64)
    if not np.array_equal(expected_groups, record_groups):
        mismatch = int(np.flatnonzero(expected_groups != record_groups)[0])
        raise V4LandscapeCompatibilityError(
            "reference record group_id does not match reference_group_ids "
            f"at row {mismatch}"
        )


def _is_plain_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
