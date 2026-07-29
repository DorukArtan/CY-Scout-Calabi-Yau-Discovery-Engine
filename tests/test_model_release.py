from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pytest

from cy_scout.artifacts import model_release
from cy_scout.artifacts.model_release import ModelInstallError, install_v4_model


class FakeResponse(io.BytesIO):
    def __init__(self, payload: bytes, url: str = "https://example.test/model.zip"):
        super().__init__(payload)
        self.headers = {"Content-Length": str(len(payload))}
        self._url = url

    def geturl(self) -> str:
        return self._url


def sha256(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def test_downloads_and_atomically_installs_verified_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    payload = b"synthetic-model-artifact"
    progress: list[tuple[int, int | None]] = []
    monkeypatch.setattr(
        model_release,
        "urlopen",
        lambda request, timeout: FakeResponse(payload),
    )

    destination = tmp_path / "models" / "v4.zip"
    result = install_v4_model(
        destination,
        url="https://example.test/model.zip",
        expected_sha256=sha256(payload),
        progress=lambda downloaded, total: progress.append((downloaded, total)),
    )

    assert result.downloaded is True
    assert result.path == destination
    assert result.sha256 == sha256(payload)
    assert destination.read_bytes() == payload
    assert progress == [(len(payload), len(payload))]
    assert not list(destination.parent.glob("*.part"))


def test_existing_verified_model_skips_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    payload = b"already-installed"
    destination = tmp_path / "v4.zip"
    destination.write_bytes(payload)

    def fail_if_called(*args, **kwargs):
        raise AssertionError("network should not be used")

    monkeypatch.setattr(model_release, "urlopen", fail_if_called)

    result = install_v4_model(destination, expected_sha256=sha256(payload))

    assert result.downloaded is False
    assert destination.read_bytes() == payload


def test_checksum_failure_preserves_existing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    destination = tmp_path / "v4.zip"
    destination.write_bytes(b"existing-file")
    monkeypatch.setattr(
        model_release,
        "urlopen",
        lambda request, timeout: FakeResponse(b"corrupt-download"),
    )

    with pytest.raises(ModelInstallError, match="SHA-256 verification"):
        install_v4_model(
            destination,
            url="https://example.test/model.zip",
            expected_sha256=sha256(b"expected-download"),
        )

    assert destination.read_bytes() == b"existing-file"
    assert not list(tmp_path.glob("*.part"))


def test_rejects_non_https_download_url(tmp_path: Path):
    with pytest.raises(ModelInstallError, match="must use HTTPS"):
        install_v4_model(
            tmp_path / "v4.zip",
            url="http://example.test/model.zip",
            expected_sha256=sha256(b"model"),
        )
