from __future__ import annotations

import json
from typing import Any


def parse_matrix_text(text: str) -> list[list[int]]:
    """Parse a matrix from JSON-style or whitespace-style text."""
    stripped = text.strip()
    if not stripped:
        raise ValueError("Matrix input is empty.")

    if stripped.startswith("["):
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Malformed JSON matrix: {exc.msg}") from exc
        return _coerce_matrix(parsed)

    rows: list[list[int]] = []
    for line in stripped.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append([int(value) for value in line.split()])
        except ValueError as exc:
            raise ValueError("Whitespace matrix rows must contain only integers.") from exc
    return _coerce_matrix(rows)


def _coerce_matrix(value: Any) -> list[list[int]]:
    if not isinstance(value, list) or not value:
        raise ValueError("Matrix must be a non-empty list of rows.")
    if not all(isinstance(row, list) and row for row in value):
        raise ValueError("Matrix rows must be non-empty lists.")

    width = len(value[0])
    matrix: list[list[int]] = []
    for row in value:
        if len(row) != width:
            raise ValueError("Matrix must be rectangular.")
        coerced_row: list[int] = []
        for entry in row:
            if isinstance(entry, bool) or not isinstance(entry, int):
                raise ValueError("Matrix entries must be integers.")
            coerced_row.append(entry)
        matrix.append(coerced_row)
    return matrix
