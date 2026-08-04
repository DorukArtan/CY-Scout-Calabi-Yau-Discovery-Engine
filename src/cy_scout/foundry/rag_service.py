from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from cy_scout.config import (
    DEFAULT_RAG_INDEX_PATH,
    FOUNDRY_LOCAL_EMBEDDING_MODEL,
)
from cy_scout.foundry.embeddings import FoundryTextEmbedder
from cy_scout.foundry.rag import LocalRAGIndex, RAGError, RAGHit


def retrieve_scientific_context(
    question: str,
    *,
    index_path: str | Path = DEFAULT_RAG_INDEX_PATH,
    k: int = 3,
    min_score: float = 0.28,
) -> tuple[RAGHit, ...]:
    """Return trusted local context, or no context when optional RAG is unavailable."""
    path = Path(index_path).expanduser().resolve()
    if not path.is_file():
        return ()
    try:
        index = LocalRAGIndex(path, _default_embedder(FOUNDRY_LOCAL_EMBEDDING_MODEL))
        return tuple(index.query(question, k=k, min_score=min_score))
    except RAGError:
        return ()


@lru_cache(maxsize=4)
def _default_embedder(model_alias: str) -> FoundryTextEmbedder:
    return FoundryTextEmbedder(model_alias)
