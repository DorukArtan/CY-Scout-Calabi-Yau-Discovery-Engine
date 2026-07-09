from __future__ import annotations

from pathlib import Path


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 100) -> list[str]:
    """Split text into overlapping chunks for future local retrieval experiments."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be nonnegative and smaller than chunk_size.")
    chunks: list[str] = []
    start = 0
    while start < len(text):
        chunks.append(text[start : start + chunk_size])
        start += chunk_size - overlap
    return chunks


def load_papers(directory: str | Path) -> list[dict]:
    """Load local markdown/text paper notes without network access."""
    root = Path(directory)
    if not root.exists():
        return []
    papers: list[dict] = []
    for path in sorted(root.glob("**/*")):
        if path.suffix.lower() not in {".md", ".txt"} or not path.is_file():
            continue
        papers.append({"path": str(path), "text": path.read_text(encoding="utf-8")})
    return papers


class LocalRAGIndex:
    """Future local retrieval index skeleton.

    This MVP does not require embeddings, vector databases, or network calls. A future
    phase can replace this skeleton with a local-only retrieval implementation.
    """

    def __init__(self) -> None:
        self.documents: list[dict] = []

    def fit(self, documents: list[dict]) -> "LocalRAGIndex":
        self.documents = list(documents)
        return self

    def query(self, query_text: str, k: int = 3) -> list[dict]:
        del query_text
        return self.documents[: max(1, k)]
