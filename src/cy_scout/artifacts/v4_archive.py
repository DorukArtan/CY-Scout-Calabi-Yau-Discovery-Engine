from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from types import MappingProxyType
from typing import Any

V4_ARTIFACT_VERSION = 4
V4_ARTIFACT_TYPE = "cy_scout_multitask_ensemble_landscape"
V4_LANDSCAPE_MEMBERS = frozenset(
    {"manifest.json", "landscape.npz", "reference_records.jsonl"}
)
V4_INFERENCE_MEMBERS = frozenset(
    {
        "manifest.json",
        "inference_reference.npz",
        "landscape.npz",
        "preprocessing.json",
        "reference_records.jsonl",
        "model_state_seed_42.pt",
        "model_state_seed_314.pt",
        "model_state_seed_2718.pt",
    }
)

_SHA256_PATTERN = re.compile(r"[0-9a-fA-F]{64}")


class V4ArchiveCompatibilityError(ValueError):
    """Raised when a V4 archive violates its declared envelope contract."""


@dataclass(frozen=True)
class V4ArchivePayload:
    path: Path
    manifest: Mapping[str, Any]
    members: Mapping[str, bytes]


def load_v4_archive(
    path: str | Path, required_members: frozenset[str]
) -> V4ArchivePayload:
    """Read the required members of a validated V4 artifact archive."""
    archive_path = Path(path)
    try:
        with zipfile.ZipFile(archive_path) as archive:
            members_by_name = _normalized_members(archive)
            missing = sorted(required_members.difference(members_by_name))
            if missing:
                raise V4ArchiveCompatibilityError(
                    "V4 archive is missing required ZIP member(s): " + ", ".join(missing)
                )
            payloads = {
                name: archive.read(members_by_name[name]) for name in required_members
            }
    except V4ArchiveCompatibilityError:
        raise
    except zipfile.BadZipFile as exc:
        raise V4ArchiveCompatibilityError(
            f"V4 archive is not a valid ZIP archive: {archive_path}"
        ) from exc
    except OSError as exc:
        raise V4ArchiveCompatibilityError(
            f"V4 archive could not be read: {archive_path}: {exc}"
        ) from exc

    manifest = _parse_manifest(payloads.pop("manifest.json"))
    _validate_manifest(manifest)
    for name, payload in payloads.items():
        _validate_checksum(manifest, name, payload)

    return V4ArchivePayload(
        path=archive_path,
        manifest=_freeze_mapping(manifest),
        members=MappingProxyType(payloads),
    )


def _normalized_members(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    members: dict[str, zipfile.ZipInfo] = {}
    for info in archive.infolist():
        name = info.filename
        normalized = PurePosixPath(name)
        normalized_name = str(normalized)
        if (
            not name
            or "\\" in name
            or normalized.is_absolute()
            or ".." in normalized.parts
            or normalized_name in {"", "."}
        ):
            raise V4ArchiveCompatibilityError(f"V4 archive contains unsafe ZIP member: {name!r}")
        if normalized_name in members:
            raise V4ArchiveCompatibilityError(
                f"V4 archive contains duplicate ZIP member: {normalized_name}"
            )
        members[normalized_name] = info
    return members


def _parse_manifest(payload: bytes) -> dict[str, Any]:
    try:
        manifest = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise V4ArchiveCompatibilityError("manifest.json is not valid UTF-8 JSON") from exc
    if not isinstance(manifest, dict):
        raise V4ArchiveCompatibilityError("manifest.json must contain a JSON object")
    return manifest


def _validate_manifest(manifest: Mapping[str, Any]) -> None:
    artifact_version = manifest.get("artifact_version")
    if (
        not isinstance(artifact_version, int)
        or isinstance(artifact_version, bool)
        or artifact_version != V4_ARTIFACT_VERSION
    ):
        raise V4ArchiveCompatibilityError(
            "Unsupported artifact_version: "
            f"{artifact_version!r}; expected {V4_ARTIFACT_VERSION}"
        )
    if manifest.get("artifact_type") != V4_ARTIFACT_TYPE:
        raise V4ArchiveCompatibilityError(
            "Unsupported artifact_type: "
            f"{manifest.get('artifact_type')!r}; expected {V4_ARTIFACT_TYPE!r}"
        )
    if not isinstance(manifest.get("member_checksums"), dict):
        raise V4ArchiveCompatibilityError("manifest member_checksums must be a JSON object")


def _validate_checksum(manifest: Mapping[str, Any], member: str, payload: bytes) -> None:
    expected = manifest["member_checksums"].get(member)
    if not isinstance(expected, str) or not _SHA256_PATTERN.fullmatch(expected):
        raise V4ArchiveCompatibilityError(
            f"manifest is missing a valid checksum for {member}"
        )
    actual = hashlib.sha256(payload).hexdigest()
    if actual != expected.lower():
        raise V4ArchiveCompatibilityError(
            f"checksum mismatch for {member}: expected {expected}, got {actual}"
        )


def _freeze_mapping(mapping: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType({key: _freeze_json(value) for key, value in mapping.items()})


def _freeze_json(value: Any) -> Any:
    if isinstance(value, dict):
        return _freeze_mapping(value)
    if isinstance(value, list):
        return tuple(_freeze_json(item) for item in value)
    return value
