from __future__ import annotations

from pathlib import Path

import pytest

from cy_scout.artifacts.v4_archive import (
    V4_ARTIFACT_TYPE,
    V4_INFERENCE_MEMBERS,
    V4ArchiveCompatibilityError,
    load_v4_archive,
)
from tests.v4_archive_factory import V4_INFERENCE_MEMBER_BYTES, write_v4_archive


def test_load_v4_archive_validates_all_required_members(tmp_path: Path):
    path = write_v4_archive(tmp_path / "v4.zip")

    payload = load_v4_archive(path, required_members=V4_INFERENCE_MEMBERS)

    assert payload.manifest["artifact_version"] == 4
    assert payload.manifest["artifact_type"] == V4_ARTIFACT_TYPE
    assert dict(payload.members) == V4_INFERENCE_MEMBER_BYTES
    assert set(payload.members) == V4_INFERENCE_MEMBERS - {"manifest.json"}
    with pytest.raises(TypeError):
        payload.manifest["artifact_version"] = 5
    with pytest.raises(TypeError):
        payload.manifest["member_checksums"]["preprocessing.json"] = "0" * 64


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        ("duplicate_member", "duplicate"),
        ("unsafe_member", "unsafe"),
        ("missing_member", "required"),
        ("invalid_utf8", "UTF-8 JSON"),
        ("invalid_json", "UTF-8 JSON"),
        ("artifact_version", "artifact_version"),
        ("artifact_version_float", "artifact_version"),
        ("artifact_type", "artifact_type"),
        ("missing_checksum", "checksum"),
        ("malformed_checksum", "checksum"),
        ("checksum", "checksum mismatch"),
    ],
)
def test_rejects_invalid_v4_archive(tmp_path: Path, mutation: str, message: str):
    path = write_v4_archive(tmp_path / "v4.zip", mutation=mutation)

    with pytest.raises(V4ArchiveCompatibilityError, match=message):
        load_v4_archive(path, required_members=V4_INFERENCE_MEMBERS)
