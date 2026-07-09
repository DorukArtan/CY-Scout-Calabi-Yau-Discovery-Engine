from __future__ import annotations

import argparse
import json
import sys

from cy_scout.domain.cicy import validate_cicy_matrix
from cy_scout.domain.matrix_io import parse_matrix_text
from cy_scout.models.predict import predict


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="cy-scout")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate_parser = subparsers.add_parser("validate")
    validate_parser.add_argument("--matrix", required=True)

    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("--matrix", required=True)
    predict_parser.add_argument("--top-k", type=int, default=3)
    predict_parser.add_argument("--no-explanation", action="store_true")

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
        if args.command == "train-info":
            print(
                "Training is intended to be run in Google Colab using "
                "notebooks/02_colab_train_baseline_model.ipynb. After training, copy "
                "artifacts to artifacts/models/baseline.joblib and "
                "artifacts/indexes/nearest.joblib."
            )
            return 0
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2
    parser.error("Unknown command")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
