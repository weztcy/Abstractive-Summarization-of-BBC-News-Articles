"""Stage `evaluate`: run locked Lead-1 and selected model on identical test IDs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import datasets

from src.config import (
    DATASET_DIR,
    ensure_dir,
    hash_id_list,
    read_json,
    read_jsonl,
    write_json,
    write_jsonl,
)
from src.metrics import evaluate_predictions
from src.model_io import SavedSummarizer, load_lead1_config, predict_lead1_batch
from src.text_utils import normalize_whitespace


def _load_test_records(output_dir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    manifest = read_json(output_dir / "splits" / "split_manifest.json")
    assignments = read_jsonl(output_dir / "splits" / "assignments.jsonl")
    ds = datasets.load_from_disk(str(DATASET_DIR))

    test_records: list[dict[str, Any]] = []
    for row in assignments:
        if row["role"] != "test":
            continue
        raw = ds[row["source_split"]][int(row["row_index"])]
        test_records.append(
            {
                "example_id": row["example_id"],
                "document_raw": raw["document"],
                "document_clean": normalize_whitespace(raw["document"]),
                "summary_clean": normalize_whitespace(raw["summary"]),
                "source_words": int(row["source_words"]),
                "source_tokens": int(row["source_tokens"]),
                "source_truncated": bool(row["source_truncated"]),
                "doc_length_group": row["doc_length_group"],
            }
        )

    expected_hash = manifest["selected_id_hashes"]["test"]
    actual_hash = hash_id_list(r["example_id"] for r in test_records)
    if actual_hash != expected_hash:
        raise ValueError("Test split integrity check failed: ID hash mismatch.")

    return test_records, manifest


def _select_error_analysis_samples(
    test_records: list[dict[str, Any]],
    lead1_rows: list[dict[str, Any]],
    model_rows: list[dict[str, Any]],
    n_per_bucket: int = 4,
) -> list[dict[str, Any]]:
    """Deterministically select traceable test examples for manual factuality audit."""
    doc_lookup = {r["example_id"]: r["document_clean"] for r in test_records}
    lead1_lookup = {r["example_id"]: r for r in lead1_rows}

    paired: list[dict[str, Any]] = []
    for m in model_rows:
        eid = m["example_id"]
        l1 = lead1_lookup[eid]
        paired.append(
            {
                "example_id": eid,
                "doc_length_group": m["doc_length_group"],
                "source_words": m["source_words"],
                "source_tokens": m["source_tokens"],
                "source_truncated": m["source_truncated"],
                "document": doc_lookup[eid],
                "target": m["target"],
                "lead1_prediction": l1["prediction"],
                "lead1_rougeL": l1["rougeL"],
                "model_prediction": m["prediction"],
                "model_rouge1": m["rouge1"],
                "model_rouge2": m["rouge2"],
                "model_rougeL": m["rougeL"],
                "model_pred_sentences": m["pred_sentences"],
                "rougeL_delta_vs_lead1": round(m["rougeL"] - l1["rougeL"], 4),
            }
        )

    selected: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _take(sorted_items: list[dict[str, Any]], tag: str, limit: int) -> None:
        taken = 0
        for item in sorted_items:
            if item["example_id"] in seen_ids:
                continue
            seen_ids.add(item["example_id"])
            entry = dict(item)
            entry["audit_bucket"] = tag
            selected.append(entry)
            taken += 1
            if taken >= limit:
                break

    # 1. Strong successes on model ROUGE-L
    _take(
        sorted(paired, key=lambda x: (-x["model_rougeL"], x["example_id"])),
        "high_rougeL_success",
        n_per_bucket,
    )
    # 2. Low ROUGE-L failures
    _take(
        sorted(paired, key=lambda x: (x["model_rougeL"], x["example_id"])),
        "low_rougeL_failure",
        n_per_bucket,
    )
    # 3. Truncated long articles
    _take(
        sorted(
            [x for x in paired if x["source_truncated"]],
            key=lambda x: (-x["source_tokens"], x["example_id"]),
        ),
        "truncated_long_article",
        n_per_bucket,
    )
    # 4. Non-1-sentence or negative delta vs Lead-1
    _take(
        sorted(
            [x for x in paired if x["model_pred_sentences"] != 1],
            key=lambda x: (x["model_rougeL"], x["example_id"]),
        ),
        "sentence_count_noncompliant",
        2,
    )
    _take(
        sorted(paired, key=lambda x: (x["rougeL_delta_vs_lead1"], x["example_id"])),
        "underperformed_lead1",
        n_per_bucket,
    )
    return selected


def run_evaluate(
    output_dir: Path,
    eval_batch_size: int = 16,
) -> dict[str, Any]:
    """Evaluate locked Lead-1 and selected model on identical test IDs."""
    selection = read_json(output_dir / "training" / "selection.json")
    effective_config = read_json(output_dir / "effective_config.json")
    data_audit = read_json(output_dir / "data_audit.json")
    test_records, split_manifest = _load_test_records(output_dir)

    models_dir = output_dir / "models"
    _ = load_lead1_config(models_dir)
    selected_model_dir = models_dir / "selected_model"
    summarizer = SavedSummarizer(selected_model_dir)

    test_ids = [r["example_id"] for r in test_records]
    test_docs = [r["document_clean"] for r in test_records]
    test_targets = [r["summary_clean"] for r in test_records]
    test_groups = [r["doc_length_group"] for r in test_records]
    test_trunc = [r["source_truncated"] for r in test_records]
    test_sw = [r["source_words"] for r in test_records]
    test_st = [r["source_tokens"] for r in test_records]

    # 1. Lead-1 predictions
    lead1_preds = predict_lead1_batch(test_docs)
    lead1_test_summary, lead1_rows = evaluate_predictions(
        ids=test_ids,
        targets=test_targets,
        predictions=lead1_preds,
        doc_length_groups=test_groups,
        source_truncated_flags=test_trunc,
        source_words=test_sw,
        source_tokens=test_st,
        model_name="lead1",
        split_name="test",
    )

    # 2. Selected model predictions using locked decoding config
    model_preds: list[str] = []
    for start in range(0, len(test_docs), eval_batch_size):
        chunk = test_docs[start : start + eval_batch_size]
        gen_out = summarizer.generate_batch(chunk)
        model_preds.extend(item["summary"] for item in gen_out)

    selected_label = selection["base_model_name"]
    model_test_summary, model_rows = evaluate_predictions(
        ids=test_ids,
        targets=test_targets,
        predictions=model_preds,
        doc_length_groups=test_groups,
        source_truncated_flags=test_trunc,
        source_words=test_sw,
        source_tokens=test_st,
        model_name=selected_label,
        split_name="test",
    )

    # Save unified predictions JSONL (one row per example per model)
    preds_path = ensure_dir(output_dir / "predictions") / "evaluation.jsonl"
    write_jsonl(preds_path, lead1_rows + model_rows)

    # Compute deltas (selected_model - lead1)
    l1_ov = lead1_test_summary["overall"]
    m_ov = model_test_summary["overall"]
    deltas = {
        "rouge1_diff": round(m_ov["rouge1"] - l1_ov["rouge1"], 4),
        "rouge2_diff": round(m_ov["rouge2"] - l1_ov["rouge2"], 4),
        "rougeL_diff": round(m_ov["rougeL"] - l1_ov["rougeL"], 4),
        "one_sentence_rate_diff": round(
            m_ov["one_sentence_rate"] - l1_ov["one_sentence_rate"], 4
        ),
    }

    error_samples = _select_error_analysis_samples(
        test_records, lead1_rows, model_rows, n_per_bucket=4
    )
    metrics_dir = ensure_dir(output_dir / "metrics")
    write_json(metrics_dir / "error_analysis_samples.json", error_samples)

    final_metrics = {
        "evaluation_protocol": {
            "test_id_hash": split_manifest["selected_id_hashes"]["test"],
            "test_count": len(test_records),
            "validation_count": split_manifest["selected_counts"]["validation"],
            "train_count": split_manifest["selected_counts"]["train"],
            "doc_length_boundaries_words": data_audit["doc_length_boundaries_words"],
            "rouge_config": model_test_summary["rouge_config"],
            "decoding_config": selection["decoding_config"],
            "seed": effective_config["seed"],
        },
        "validation_summary_locked": {
            "lead1": selection["lead1_validation_metrics"],
            "selected_model": selection["selected_validation_metrics"],
        },
        "test_results": {
            "lead1": lead1_test_summary,
            "selected_model": model_test_summary,
            "delta_selected_minus_lead1": deltas,
        },
        "artifacts": {
            "evaluation_jsonl": str(preds_path),
            "error_analysis_samples_json": str(metrics_dir / "error_analysis_samples.json"),
        },
    }
    write_json(metrics_dir / "final.json", final_metrics)
    return final_metrics
