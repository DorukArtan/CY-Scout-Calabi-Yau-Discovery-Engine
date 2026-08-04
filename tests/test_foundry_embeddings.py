from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from cy_scout.foundry.embeddings import FoundryTextEmbedder


@dataclass
class _EmbeddingRow:
    embedding: list[float]
    index: int


@dataclass
class _EmbeddingResponse:
    data: list[_EmbeddingRow]


class _FakeClient:
    def generate_embedding(self, text):
        assert text == "single"
        return _EmbeddingResponse([_EmbeddingRow([1.0, 2.0], 0)])

    def generate_embeddings(self, texts):
        assert texts == ["first", "second"]
        return _EmbeddingResponse(
            [
                _EmbeddingRow([3.0, 4.0], 1),
                _EmbeddingRow([1.0, 2.0], 0),
            ]
        )


class _FakeModel:
    def __init__(self):
        self.downloaded = False
        self.loaded = False
        self.unloaded = False

    def download(self, progress):
        self.downloaded = True
        progress(100.0)

    def load(self):
        self.loaded = True

    def unload(self):
        self.unloaded = True

    def get_embedding_client(self):
        return _FakeClient()


class _FakeCatalog:
    def __init__(self, model):
        self.model = model

    def get_model(self, alias):
        assert alias == "embedding-model"
        return self.model


class _FakeManager:
    def __init__(self, model):
        self.catalog = _FakeCatalog(model)


def test_foundry_embedding_adapter_handles_single_and_ordered_batch(monkeypatch):
    model = _FakeModel()
    progress = []
    monkeypatch.setattr(
        "cy_scout.foundry.embeddings._get_sdk_manager",
        lambda: _FakeManager(model),
    )
    embedder = FoundryTextEmbedder("embedding-model", progress=progress.append)

    single = embedder.embed(["single"])
    batch = embedder.embed(["first", "second"])
    embedder.unload()

    np.testing.assert_array_equal(single, [[1.0, 2.0]])
    np.testing.assert_array_equal(batch, [[1.0, 2.0], [3.0, 4.0]])
    assert progress == [100.0]
    assert model.downloaded is True
    assert model.loaded is True
    assert model.unloaded is True
