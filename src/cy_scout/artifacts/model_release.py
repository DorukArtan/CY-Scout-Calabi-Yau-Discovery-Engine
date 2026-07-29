from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from cy_scout.config import DEFAULT_V4_MODEL_PATH

V4_MODEL_RELEASE_TAG = "model-v4"
V4_MODEL_FILENAME = "cy_scout_model_bundle_v4.zip"
V4_MODEL_URL = (
    "https://github.com/DorukArtan/CY-Scout-Calabi-Yau-Discovery-Engine/"
    f"releases/download/{V4_MODEL_RELEASE_TAG}/{V4_MODEL_FILENAME}"
)
V4_MODEL_SHA256 = "b8ff176aa8e8af378d36f6698c94a66f841f612efc3814c4b4959ced62884371"

ProgressCallback = Callable[[int, int | None], None]


class ModelInstallError(RuntimeError):
    """Raised when the official model artifact cannot be installed safely."""


@dataclass(frozen=True)
class ModelInstallResult:
    path: Path
    downloaded: bool
    sha256: str


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def install_v4_model(
    destination: str | Path = DEFAULT_V4_MODEL_PATH,
    *,
    url: str = V4_MODEL_URL,
    expected_sha256: str = V4_MODEL_SHA256,
    timeout: float = 120.0,
    progress: ProgressCallback | None = None,
) -> ModelInstallResult:
    """Install the official V4 release atomically after SHA-256 verification."""
    destination_path = Path(destination).expanduser()
    expected = _validate_sha256(expected_sha256)

    if destination_path.is_file():
        current = file_sha256(destination_path)
        if current == expected:
            return ModelInstallResult(destination_path, downloaded=False, sha256=current)

    _validate_download_url(url)
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None

    try:
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination_path.name}.",
            suffix=".part",
            dir=destination_path.parent,
        )
        temporary_path = Path(temporary_name)
        with os.fdopen(file_descriptor, "wb") as output:
            request = Request(url, headers={"User-Agent": "CY-Scout/0.1 model installer"})
            with urlopen(request, timeout=timeout) as response:
                final_url = response.geturl()
                _validate_download_url(final_url)
                total = _content_length(response.headers.get("Content-Length"))
                downloaded = 0
                while chunk := response.read(1024 * 1024):
                    output.write(chunk)
                    downloaded += len(chunk)
                    if progress is not None:
                        progress(downloaded, total)

        actual = file_sha256(temporary_path)
        if actual != expected:
            raise ModelInstallError(
                "Downloaded V4 model failed SHA-256 verification: "
                f"expected {expected}, got {actual}."
            )
        temporary_path.replace(destination_path)
        return ModelInstallResult(destination_path, downloaded=True, sha256=actual)
    except ModelInstallError:
        raise
    except (HTTPError, URLError, OSError) as exc:
        raise ModelInstallError(f"Could not install the V4 model: {exc}") from exc
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _validate_sha256(value: str) -> str:
    normalized = value.strip().lower()
    is_hexadecimal = all(
        character in "0123456789abcdef" for character in normalized
    )
    if len(normalized) != 64 or not is_hexadecimal:
        raise ModelInstallError("The expected model SHA-256 value is invalid.")
    return normalized


def _validate_download_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ModelInstallError("The model download URL must use HTTPS.")


def _content_length(value: str | None) -> int | None:
    if value is None:
        return None
    try:
        length = int(value)
    except ValueError:
        return None
    return length if length >= 0 else None
