from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from cy_scout.foundry.rag import (
    LocalRAGIndex,
    RAGError,
    build_rag_index,
    chunk_markdown,
    load_source_manifest,
    read_index_status,
)


class FakeEmbedder:
    def __init__(self, model_alias: str = "fake-embedding-v1", dimension: int = 3):
        self.model_alias = model_alias
        self.dimension = dimension

    def embed(self, texts):
        rows = []
        for text in texts:
            normalized = text.casefold()
            base = [
                1.0 if "hodge" in normalized or "kähler" in normalized else 0.0,
                1.0 if "cicy" in normalized or "katalog" in normalized else 0.0,
                0.1,
            ]
            if not any(base[:2]):
                base[2] = 1.0
            rows.append((base + [0.0] * self.dimension)[: self.dimension])
        return np.asarray(rows, dtype=np.float32)


def _write_manifest(root: Path) -> Path:
    knowledge = root / "knowledge"
    knowledge.mkdir()
    (knowledge / "hodge.md").write_text(
        "# Hodge sayıları\n\nh11, Kähler sınıflarıyla ilişkilidir.",
        encoding="utf-8",
    )
    (knowledge / "catalog.md").write_text(
        "# CICY kataloğu\n\nCICY katalog kimliği bir referans kaydı belirtir.",
        encoding="utf-8",
    )
    manifest = {
        "schema_version": 1,
        "sources": [
            {
                "source_id": "hodge-note",
                "title": "Hodge Note",
                "url": "https://example.edu/hodge",
                "license": "Test summary",
                "path": "hodge.md",
            },
            {
                "source_id": "catalog-note",
                "title": "Catalog Note",
                "url": "https://example.edu/catalog",
                "license": "Test summary",
                "path": "catalog.md",
            },
        ],
    }
    manifest_path = knowledge / "sources.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


def test_markdown_chunking_preserves_section_names():
    chunks = chunk_markdown(
        "# First\n\nHodge content.\n\n# Second\n\nCatalog content.",
        chunk_size=80,
        overlap=10,
    )

    assert chunks == [
        ("First", "Hodge content."),
        ("Second", "Catalog content."),
    ]


def test_manifest_rejects_path_traversal(tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (tmp_path / "outside.md").write_text("not allowlisted", encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "sources": [
            {
                "source_id": "outside",
                "title": "Outside",
                "url": "https://example.edu/outside",
                "license": "Test",
                "path": "../outside.md",
            }
        ],
    }
    manifest_path = knowledge / "sources.json"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(RAGError, match="escapes the knowledge directory"):
        load_source_manifest(manifest_path)


def test_build_and_query_local_index(tmp_path):
    manifest_path = _write_manifest(tmp_path)
    index_path = tmp_path / "indexes" / "scientific.sqlite3"
    embedder = FakeEmbedder()

    result = build_rag_index(manifest_path, index_path, embedder)
    hits = LocalRAGIndex(index_path, embedder).query(
        "Hodge ve Kähler ne demek?",
        k=1,
        min_score=0.2,
    )
    status = read_index_status(index_path)

    assert result.source_count == 2
    assert result.chunk_count == 2
    assert result.embedding_dimension == 3
    assert len(result.corpus_sha256) == 64
    assert hits[0].source_id == "hodge-note"
    assert hits[0].title == "Hodge Note"
    assert hits[0].url == "https://example.edu/hodge"
    assert status.exists is True
    assert status.source_count == 2
    assert status.chunk_count == 2
    assert status.embedding_model == "fake-embedding-v1"


def test_query_rejects_changed_embedding_model(tmp_path):
    manifest_path = _write_manifest(tmp_path)
    index_path = tmp_path / "scientific.sqlite3"
    build_rag_index(manifest_path, index_path, FakeEmbedder())

    with pytest.raises(RAGError, match="does not match"):
        LocalRAGIndex(
            index_path,
            FakeEmbedder(model_alias="different-model"),
        ).query("Hodge nedir?")


def test_query_rejects_changed_embedding_dimension(tmp_path):
    manifest_path = _write_manifest(tmp_path)
    index_path = tmp_path / "scientific.sqlite3"
    build_rag_index(manifest_path, index_path, FakeEmbedder())

    with pytest.raises(RAGError, match="dimension does not match"):
        LocalRAGIndex(
            index_path,
            FakeEmbedder(dimension=4),
        ).query("Hodge nedir?")
