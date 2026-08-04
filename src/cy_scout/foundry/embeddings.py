from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np

from cy_scout.foundry.rag import RAGUnavailable

_SDK_LOCK = threading.Lock()
_SDK_MANAGER: Any | None = None


class FoundryTextEmbedder:
    """Lazy adapter for the optional Microsoft Foundry Local embedding SDK."""

    def __init__(
        self,
        model_alias: str,
        *,
        progress: Callable[[float], None] | None = None,
    ) -> None:
        if not model_alias.strip():
            raise ValueError("Foundry embedding model alias must not be empty.")
        self._model_alias = model_alias.strip()
        self._progress = progress
        self._model: Any | None = None
        self._client: Any | None = None

    @property
    def model_alias(self) -> str:
        return self._model_alias

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        values = [text.strip() for text in texts]
        if not values or any(not text for text in values):
            raise ValueError("Embedding inputs must contain non-empty text.")
        client = self._get_client()
        try:
            response = (
                client.generate_embedding(values[0])
                if len(values) == 1
                else client.generate_embeddings(values)
            )
            rows = list(response.data)
            if rows and all(isinstance(getattr(row, "index", None), int) for row in rows):
                rows.sort(key=lambda row: row.index)
            return np.asarray([row.embedding for row in rows], dtype=np.float32)
        except Exception as exc:
            raise RAGUnavailable(f"Foundry Local embedding request failed: {exc}") from exc

    def unload(self) -> None:
        if self._model is None:
            return
        try:
            self._model.unload()
        finally:
            self._model = None
            self._client = None

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        manager = _get_sdk_manager()
        try:
            model = manager.catalog.get_model(self.model_alias)
            model.download(self._progress or (lambda _progress: None))
            model.load()
            client = model.get_embedding_client()
        except Exception as exc:
            raise RAGUnavailable(
                "Foundry Local embedding model could not be downloaded or loaded: "
                f"{exc}"
            ) from exc
        self._model = model
        self._client = client
        return client


def _get_sdk_manager() -> Any:
    global _SDK_MANAGER
    if _SDK_MANAGER is not None:
        return _SDK_MANAGER
    with _SDK_LOCK:
        if _SDK_MANAGER is not None:
            return _SDK_MANAGER
        try:
            from foundry_local_sdk import Configuration, FoundryLocalManager
        except ImportError as exc:
            raise RAGUnavailable(
                "Microsoft Foundry Local SDK is not installed. Run ./setup.sh or "
                "install the 'rag' optional dependency."
            ) from exc
        try:
            FoundryLocalManager.initialize(Configuration(app_name="cy-scout-rag"))
            _SDK_MANAGER = FoundryLocalManager.instance
        except Exception as exc:
            raise RAGUnavailable(f"Foundry Local SDK initialization failed: {exc}") from exc
    return _SDK_MANAGER
