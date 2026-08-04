from __future__ import annotations

import argparse
import json
import sys

from cy_scout.artifacts.model_release import (
    ModelInstallError,
    install_v4_model,
)
from cy_scout.config import (
    DEFAULT_RAG_INDEX_PATH,
    DEFAULT_RAG_MANIFEST_PATH,
    DEFAULT_V4_MODEL_PATH,
    FOUNDRY_LOCAL_EMBEDDING_MODEL,
)
from cy_scout.domain.cicy import validate_cicy_matrix
from cy_scout.domain.matrix_io import parse_matrix_text
from cy_scout.foundry.embeddings import FoundryTextEmbedder
from cy_scout.foundry.rag import RAGError, build_rag_index, read_index_status
from cy_scout.models.predict import COLAB_TRAINING_MESSAGE, predict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cy-scout")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser("validate")
    validate_parser.add_argument("--matrix", required=True)

    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("--matrix", required=True)
    predict_parser.add_argument("--top-k", type=int, default=3)
    predict_parser.add_argument("--no-explanation", action="store_true")

    setup_parser = subparsers.add_parser(
        "setup",
        help="Download and verify the official V4 model when it is missing.",
    )
    setup_parser.add_argument(
        "--model-path",
        default=str(DEFAULT_V4_MODEL_PATH),
        help=argparse.SUPPRESS,
    )

    rag_build_parser = subparsers.add_parser(
        "rag-build",
        help="Build the optional local scientific RAG index with Foundry Local.",
    )
    rag_build_parser.add_argument(
        "--manifest",
        default=str(DEFAULT_RAG_MANIFEST_PATH),
    )
    rag_build_parser.add_argument(
        "--index-path",
        default=str(DEFAULT_RAG_INDEX_PATH),
    )
    rag_build_parser.add_argument(
        "--embedding-model",
        default=FOUNDRY_LOCAL_EMBEDDING_MODEL,
    )

    rag_status_parser = subparsers.add_parser(
        "rag-status",
        help="Show the state of the optional local scientific RAG index.",
    )
    rag_status_parser.add_argument(
        "--index-path",
        default=str(DEFAULT_RAG_INDEX_PATH),
    )

    subparsers.add_parser("train-info")

    args = parser.parse_args(argv)
    try:
        if args.command == "validate":
            matrix = parse_matrix_text(args.matrix)
            result = validate_cicy_matrix(matrix)
            print(json.dumps(result.model_dump(), indent=2))
            return 0
        if args.command == "predict":
            matrix = parse_matrix_text(args.matrix)
            result = predict(
                matrix,
                include_explanation=not args.no_explanation,
                top_k=args.top_k,
            )
            print(json.dumps(result.model_dump(), indent=2))
            return 0
        if args.command == "setup":
            print("Checking the CY-Scout V4 model...")

            last_percent = -1

            def show_progress(downloaded: int, total: int | None) -> None:
                nonlocal last_percent
                if total:
                    percent = min(100, int(downloaded * 100 / total))
                    if percent >= last_percent + 5 or percent == 100:
                        print(f"\rDownloading model: {percent:3d}%", end="", flush=True)
                        last_percent = percent

            result = install_v4_model(args.model_path, progress=show_progress)
            if result.downloaded and last_percent >= 0:
                print()
            action = "Downloaded and verified" if result.downloaded else "Already installed"
            print(f"{action}: {result.path}")
            return 0
        if args.command == "rag-build":
            print(
                "Preparing the Foundry Local embedding model "
                f"'{args.embedding_model}'..."
            )
            last_percent = -1

            def show_embedding_progress(progress: float) -> None:
                nonlocal last_percent
                percent = min(100, max(0, int(progress)))
                if percent >= last_percent + 5 or percent == 100:
                    print(
                        f"\rEmbedding model download: {percent:3d}%",
                        end="",
                        flush=True,
                    )
                    last_percent = percent

            embedder = FoundryTextEmbedder(
                args.embedding_model,
                progress=show_embedding_progress,
            )
            try:
                result = build_rag_index(
                    args.manifest,
                    args.index_path,
                    embedder,
                )
            finally:
                embedder.unload()
            if last_percent >= 0:
                print()
            print(f"Scientific RAG index: {result.index_path}")
            print(f"Sources: {result.source_count}")
            print(f"Chunks: {result.chunk_count}")
            print(f"Embedding dimension: {result.embedding_dimension}")
            print(f"Embedding model: {result.embedding_model}")
            print(f"Corpus SHA-256: {result.corpus_sha256}")
            return 0
        if args.command == "rag-status":
            status = read_index_status(args.index_path)
            if not status.exists:
                print(f"Scientific RAG index is not built: {status.index_path}")
                return 1
            print(f"Scientific RAG index: {status.index_path}")
            print(f"Sources: {status.source_count}")
            print(f"Chunks: {status.chunk_count}")
            print(f"Embedding dimension: {status.embedding_dimension}")
            print(f"Embedding model: {status.embedding_model}")
            print(f"Corpus SHA-256: {status.corpus_sha256}")
            return 0
        if args.command == "train-info":
            print(COLAB_TRAINING_MESSAGE)
            return 0
    except ModelInstallError as exc:
        print(f"Setup error: {exc}", file=sys.stderr)
        return 1
    except RAGError as exc:
        print(f"RAG error: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    parser.error("Unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
