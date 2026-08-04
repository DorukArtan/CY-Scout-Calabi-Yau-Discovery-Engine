from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.parse import urlparse

import numpy as np

RAG_INDEX_SCHEMA_VERSION = "1"


class RAGError(RuntimeError):
    """Raised when the local scientific retrieval layer cannot be used safely."""


class RAGUnavailable(RAGError):
    """Raised when the optional local RAG dependency or index is unavailable."""


class TextEmbedder(Protocol):
    @property
    def model_alias(self) -> str: ...

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


@dataclass(frozen=True)
class RAGSource:
    source_id: str
    title: str
    url: str
    license: str
    path: Path


@dataclass(frozen=True)
class RAGChunk:
    chunk_id: str
    source_id: str
    title: str
    url: str
    section: str
    content: str


@dataclass(frozen=True)
class RAGHit:
    source_id: str
    title: str
    url: str
    section: str
    content: str
    score: float


@dataclass(frozen=True)
class RAGBuildResult:
    index_path: Path
    source_count: int
    chunk_count: int
    embedding_dimension: int
    embedding_model: str
    corpus_sha256: str


@dataclass(frozen=True)
class RAGIndexStatus:
    index_path: Path
    exists: bool
    source_count: int = 0
    chunk_count: int = 0
    embedding_dimension: int | None = None
    embedding_model: str | None = None
    corpus_sha256: str | None = None


def chunk_text(text: str, chunk_size: int = 900, overlap: int = 120) -> list[str]:
    """Split text into bounded chunks, preferring paragraph boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be nonnegative and smaller than chunk_size.")

    normalized = re.sub(r"[ \t]+", " ", text).strip()
    if not normalized:
        return []
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", normalized) if part.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        candidates = _split_oversized_text(paragraph, chunk_size, overlap)
        for candidate in candidates:
            combined = f"{current}\n\n{candidate}".strip() if current else candidate
            if len(combined) <= chunk_size:
                current = combined
                continue
            if current:
                chunks.append(current)
            prefix = current[-overlap:].lstrip() if overlap and current else ""
            current = f"{prefix}\n\n{candidate}".strip() if prefix else candidate
            if len(current) > chunk_size:
                oversized = _split_oversized_text(current, chunk_size, overlap)
                chunks.extend(oversized[:-1])
                current = oversized[-1]
    if current:
        chunks.append(current)
    return chunks


def chunk_markdown(
    text: str,
    *,
    chunk_size: int = 900,
    overlap: int = 120,
) -> list[tuple[str, str]]:
    """Return ``(section, content)`` chunks while preserving Markdown headings."""
    sections: list[tuple[str, str]] = []
    current_heading = "Overview"
    current_lines: list[str] = []

    def flush() -> None:
        body = "\n".join(current_lines).strip()
        if body:
            sections.extend(
                (current_heading, part)
                for part in chunk_text(body, chunk_size=chunk_size, overlap=overlap)
            )

    for line in text.splitlines():
        heading = re.match(r"^#{1,6}\s+(.+?)\s*$", line)
        if heading:
            flush()
            current_heading = heading.group(1).strip()
            current_lines = []
        else:
            current_lines.append(line)
    flush()
    return sections


def load_papers(directory: str | Path) -> list[dict[str, str]]:
    """Load local Markdown/text notes without making network requests."""
    root = Path(directory)
    if not root.exists():
        return []
    papers: list[dict[str, str]] = []
    for path in sorted(root.glob("**/*")):
        if path.suffix.lower() not in {".md", ".txt"} or not path.is_file():
            continue
        papers.append({"path": str(path), "text": path.read_text(encoding="utf-8")})
    return papers


def load_source_manifest(manifest_path: str | Path) -> list[RAGSource]:
    """Load a tracked source allowlist and reject paths outside its directory."""
    path = Path(manifest_path).expanduser().resolve()
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise RAGUnavailable(f"Scientific source manifest not found: {path}") from exc
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise RAGError(f"Scientific source manifest could not be read: {exc}") from exc
    if not isinstance(payload, dict) or payload.get("schema_version") != 1:
        raise RAGError("Scientific source manifest must use schema_version 1.")
    entries = payload.get("sources")
    if not isinstance(entries, list) or not entries:
        raise RAGError("Scientific source manifest must contain a non-empty sources list.")

    root = path.parent
    sources: list[RAGSource] = []
    seen_ids: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            raise RAGError("Every scientific source entry must be an object.")
        source_id = _required_manifest_text(entry, "source_id")
        title = _required_manifest_text(entry, "title")
        url = _required_manifest_text(entry, "url")
        license_name = _required_manifest_text(entry, "license")
        relative_path = Path(_required_manifest_text(entry, "path"))
        if source_id in seen_ids or not re.fullmatch(r"[a-z0-9][a-z0-9_-]*", source_id):
            raise RAGError(f"Invalid or duplicate scientific source_id: {source_id}")
        seen_ids.add(source_id)
        parsed_url = urlparse(url)
        if (
            parsed_url.scheme != "https"
            or not parsed_url.hostname
            or parsed_url.username is not None
            or parsed_url.password is not None
        ):
            raise RAGError(f"Scientific source URL must be a public HTTPS URL: {url}")
        if relative_path.is_absolute():
            raise RAGError(f"Scientific source path must be relative: {relative_path}")
        source_path = (root / relative_path).resolve()
        if not source_path.is_relative_to(root):
            raise RAGError(
                "Scientific source path escapes the knowledge directory: "
                f"{relative_path}"
            )
        if source_path.suffix.lower() not in {".md", ".txt"} or not source_path.is_file():
            raise RAGError(f"Scientific source note is missing or unsupported: {relative_path}")
        sources.append(
            RAGSource(
                source_id=source_id,
                title=title,
                url=url,
                license=license_name,
                path=source_path,
            )
        )
    return sources


def build_rag_index(
    manifest_path: str | Path,
    index_path: str | Path,
    embedder: TextEmbedder,
    *,
    chunk_size: int = 900,
    overlap: int = 120,
) -> RAGBuildResult:
    """Build an atomic SQLite index from the tracked scientific source allowlist."""
    sources = load_source_manifest(manifest_path)
    chunks: list[RAGChunk] = []
    digest = hashlib.sha256()
    for source in sources:
        text = source.path.read_text(encoding="utf-8")
        digest.update(
            json.dumps(
                {
                    "source_id": source.source_id,
                    "title": source.title,
                    "url": source.url,
                    "license": source.license,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        )
        digest.update(b"\0")
        digest.update(text.encode("utf-8"))
        for position, (section, content) in enumerate(
            chunk_markdown(text, chunk_size=chunk_size, overlap=overlap)
        ):
            chunks.append(
                RAGChunk(
                    chunk_id=f"{source.source_id}:{position}",
                    source_id=source.source_id,
                    title=source.title,
                    url=source.url,
                    section=section,
                    content=content,
                )
            )
    if not chunks:
        raise RAGError("Scientific source manifest produced no indexable text chunks.")

    embeddings = _normalized_embeddings(embedder.embed([chunk.content for chunk in chunks]))
    if embeddings.shape[0] != len(chunks):
        raise RAGError("Embedding provider returned an unexpected number of rows.")
    destination = Path(index_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as temporary:
            temporary_name = temporary.name
        with sqlite3.connect(temporary_name) as connection:
            _create_schema(connection)
            metadata = {
                "schema_version": RAG_INDEX_SCHEMA_VERSION,
                "embedding_model": embedder.model_alias,
                "embedding_dimension": str(embeddings.shape[1]),
                "source_count": str(len(sources)),
                "chunk_count": str(len(chunks)),
                "corpus_sha256": digest.hexdigest(),
            }
            connection.executemany(
                "INSERT INTO metadata(key, value) VALUES (?, ?)", metadata.items()
            )
            connection.executemany(
                """
                INSERT INTO chunks(
                    chunk_id, source_id, title, url, section, content, embedding
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    (
                        chunk.chunk_id,
                        chunk.source_id,
                        chunk.title,
                        chunk.url,
                        chunk.section,
                        chunk.content,
                        embeddings[position].astype("<f4", copy=False).tobytes(),
                    )
                    for position, chunk in enumerate(chunks)
                ),
            )
            connection.commit()
        os.replace(temporary_name, destination)
        temporary_name = None
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)

    return RAGBuildResult(
        index_path=destination,
        source_count=len(sources),
        chunk_count=len(chunks),
        embedding_dimension=int(embeddings.shape[1]),
        embedding_model=embedder.model_alias,
        corpus_sha256=digest.hexdigest(),
    )


class LocalRAGIndex:
    """Read-only cosine-similarity retrieval over a small local SQLite index."""

    def __init__(self, index_path: str | Path, embedder: TextEmbedder) -> None:
        self.index_path = Path(index_path).expanduser().resolve()
        self.embedder = embedder

    def query(
        self,
        query_text: str,
        *,
        k: int = 3,
        min_score: float = 0.28,
    ) -> list[RAGHit]:
        if not query_text.strip():
            raise ValueError("query_text must not be empty.")
        if k < 1:
            raise ValueError("k must be positive.")
        if not -1.0 <= min_score <= 1.0:
            raise ValueError("min_score must be between -1 and 1.")
        if not self.index_path.is_file():
            raise RAGUnavailable(f"Scientific RAG index not found: {self.index_path}")

        try:
            with _readonly_connection(self.index_path) as connection:
                metadata = _read_metadata(connection)
                _validate_index_metadata(metadata, self.embedder.model_alias)
                dimension = int(metadata["embedding_dimension"])
                rows = connection.execute(
                    """
                    SELECT source_id, title, url, section, content, embedding
                    FROM chunks ORDER BY chunk_id
                    """
                ).fetchall()
        except (sqlite3.Error, KeyError, ValueError) as exc:
            raise RAGError(f"Scientific RAG index could not be queried: {exc}") from exc

        query_embedding = _normalized_embeddings(self.embedder.embed([query_text]))
        if query_embedding.shape[0] != 1:
            raise RAGError("Embedding provider must return exactly one query embedding.")
        if query_embedding.shape[1] != dimension:
            raise RAGError(
                "Query embedding dimension does not match the scientific RAG index."
            )

        scored: list[RAGHit] = []
        for source_id, title, url, section, content, embedding_blob in rows:
            vector = np.frombuffer(embedding_blob, dtype="<f4")
            if vector.shape != (dimension,) or not np.all(np.isfinite(vector)):
                raise RAGError("Scientific RAG index contains a malformed embedding.")
            score = float(np.dot(query_embedding[0], vector))
            if score >= min_score:
                scored.append(
                    RAGHit(
                        source_id=str(source_id),
                        title=str(title),
                        url=str(url),
                        section=str(section),
                        content=str(content),
                        score=score,
                    )
                )
        scored.sort(key=lambda hit: (-hit.score, hit.source_id, hit.section))
        return scored[:k]


def read_index_status(index_path: str | Path) -> RAGIndexStatus:
    path = Path(index_path).expanduser().resolve()
    if not path.is_file():
        return RAGIndexStatus(index_path=path, exists=False)
    try:
        with _readonly_connection(path) as connection:
            metadata = _read_metadata(connection)
            _validate_index_metadata(metadata)
    except (sqlite3.Error, KeyError, ValueError) as exc:
        raise RAGError(f"Scientific RAG index is invalid: {exc}") from exc
    return RAGIndexStatus(
        index_path=path,
        exists=True,
        source_count=int(metadata["source_count"]),
        chunk_count=int(metadata["chunk_count"]),
        embedding_dimension=int(metadata["embedding_dimension"]),
        embedding_model=metadata["embedding_model"],
        corpus_sha256=metadata["corpus_sha256"],
    )


def _split_oversized_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    if len(text) <= chunk_size:
        return [text]
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        if end < len(text):
            boundary = text.rfind(" ", start, end)
            if boundary > start + chunk_size // 2:
                end = boundary
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return [chunk for chunk in chunks if chunk]


def _required_manifest_text(entry: dict[str, object], key: str) -> str:
    value = entry.get(key)
    if not isinstance(value, str) or not value.strip():
        raise RAGError(f"Scientific source field {key!r} must be non-empty text.")
    return value.strip()


def _normalized_embeddings(values: object) -> np.ndarray:
    try:
        matrix = np.asarray(values, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise RAGError("Embedding provider returned non-numeric values.") from exc
    if matrix.ndim != 2 or matrix.shape[0] < 1 or matrix.shape[1] < 1:
        raise RAGError("Embedding provider must return a non-empty two-dimensional array.")
    if not np.all(np.isfinite(matrix)):
        raise RAGError("Embedding provider returned non-finite values.")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if np.any(norms <= 0):
        raise RAGError("Embedding provider returned a zero-length vector.")
    return (matrix / norms).astype(np.float32)


def _create_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(
        """
        CREATE TABLE metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );
        CREATE TABLE chunks (
            chunk_id TEXT PRIMARY KEY,
            source_id TEXT NOT NULL,
            title TEXT NOT NULL,
            url TEXT NOT NULL,
            section TEXT NOT NULL,
            content TEXT NOT NULL,
            embedding BLOB NOT NULL
        );
        """
    )


def _readonly_connection(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)


def _read_metadata(connection: sqlite3.Connection) -> dict[str, str]:
    return dict(connection.execute("SELECT key, value FROM metadata").fetchall())


def _validate_index_metadata(
    metadata: dict[str, str],
    expected_model: str | None = None,
) -> None:
    required = {
        "schema_version",
        "embedding_model",
        "embedding_dimension",
        "source_count",
        "chunk_count",
        "corpus_sha256",
    }
    if not required.issubset(metadata):
        raise RAGError("Scientific RAG index metadata is incomplete.")
    if metadata["schema_version"] != RAG_INDEX_SCHEMA_VERSION:
        raise RAGError("Scientific RAG index schema is incompatible.")
    if expected_model is not None and metadata["embedding_model"] != expected_model:
        raise RAGError(
            "Configured embedding model does not match the scientific RAG index."
        )
    for key in ("embedding_dimension", "source_count", "chunk_count"):
        if int(metadata[key]) < 1:
            raise RAGError(f"Scientific RAG index metadata field {key} is invalid.")
    if not re.fullmatch(r"[0-9a-f]{64}", metadata["corpus_sha256"]):
        raise RAGError("Scientific RAG corpus checksum is invalid.")
