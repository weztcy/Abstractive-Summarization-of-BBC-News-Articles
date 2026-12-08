"""Stage `predict`: validate JSONL inputs and run inference from saved artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.config import resolve_path, write_jsonl
from src.model_io import SavedSummarizer
from src.text_utils import normalize_whitespace


def load_and_validate_inference_jsonl(input_path: Path) -> list[dict[str, Any]]:
    """Read and strictly validate JSONL input, raising line-numbered errors on invalid rows."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    raw_lines = input_path.read_text(encoding="utf-8-sig").splitlines()
    if not raw_lines:
        raise ValueError(f"Input file '{input_path}' is empty (0 lines).")

    validated: list[dict[str, Any]] = []
    for line_no, raw_line in enumerate(raw_lines, start=1):
        if not raw_line.strip():
            raise ValueError(
                f"Line {line_no}: empty line; expected a JSON object with a non-empty 'document' string."
            )
        try:
            obj = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Line {line_no}: invalid JSON ({exc.msg}).") from exc

        if not isinstance(obj, dict):
            raise ValueError(
                f"Line {line_no}: expected a JSON object, got {type(obj).__name__}."
            )
        if "document" not in obj:
            raise ValueError(
                f"Line {line_no}: missing required field 'document'."
            )
        doc = obj["document"]
        if not isinstance(doc, str):
            raise ValueError(
                f"Line {line_no}: field 'document' must be a string, got {type(doc).__name__}."
            )
        if not normalize_whitespace(doc):
            raise ValueError(
                f"Line {line_no}: field 'document' is empty or whitespace-only."
            )
        validated.append({"line_no": line_no, "payload": obj, "document": doc})
    return validated


def run_predict(
    output_dir: Path,
    input_path: str | Path,
    output_path: str | Path,
    batch_size: int = 16,
) -> list[dict[str, Any]]:
    """Run batch inference using saved selected_model artifacts."""
    in_path = resolve_path(input_path)
    out_path = resolve_path(output_path)

    model_dir = output_dir / "models" / "selected_model"
    if not model_dir.exists():
        raise FileNotFoundError(
            f"Saved model directory not found at '{model_dir}'. Run train first."
        )

    rows = load_and_validate_inference_jsonl(in_path)
    summarizer = SavedSummarizer(model_dir)

    documents = [r["document"] for r in rows]
    predictions: list[dict[str, Any]] = []
    for start in range(0, len(documents), batch_size):
        chunk_rows = rows[start : start + batch_size]
        chunk_docs = documents[start : start + batch_size]
        gen_outputs = summarizer.generate_batch(chunk_docs)
        for row, gen in zip(chunk_rows, gen_outputs):
            record: dict[str, Any] = {}
            if "id" in row["payload"]:
                record["id"] = row["payload"]["id"]
            record["summary"] = gen["summary"]
            record["source_truncated"] = gen["source_truncated"]
            record["sentence_count"] = gen["sentence_count"]
            record["source_tokens"] = gen["source_tokens"]
            record["max_input_length"] = gen["max_input_length"]
            predictions.append(record)

    write_jsonl(out_path, predictions)
    return predictions
