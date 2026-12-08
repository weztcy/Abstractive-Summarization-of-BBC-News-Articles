"""Stage `prepare`: dataset verification, audit, deduplication, and split assignments."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import datasets
import numpy as np
from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

from src.config import (
    DATASET_DIR,
    DEFAULT_MAX_INPUT_LENGTH,
    DEFAULT_MAX_TARGET_LENGTH,
    DEFAULT_MODEL_NAME,
    DEFAULT_SEED,
    ensure_dir,
    get_environment_info,
    hash_id_list,
    read_json,
    write_json,
    write_jsonl,
)
from src.text_utils import (
    SENTENCE_SEGMENTATION_RULE,
    canonical_doc_key,
    count_sentences,
    format_model_input,
    normalize_whitespace,
    word_count,
)


def _compute_numeric_stats(values: list[int]) -> dict[str, Any]:
    if not values:
        return {
            "count": 0,
            "min": 0,
            "mean": 0.0,
            "median": 0.0,
            "p75": 0.0,
            "p90": 0.0,
            "p95": 0.0,
            "p99": 0.0,
            "max": 0,
        }
    arr = np.asarray(values, dtype=np.int64)
    return {
        "count": int(arr.size),
        "min": int(arr.min()),
        "mean": round(float(arr.mean()), 2),
        "median": round(float(np.percentile(arr, 50)), 2),
        "p75": round(float(np.percentile(arr, 75)), 2),
        "p90": round(float(np.percentile(arr, 90)), 2),
        "p95": round(float(np.percentile(arr, 95)), 2),
        "p99": round(float(np.percentile(arr, 99)), 2),
        "max": int(arr.max()),
    }


def _batch_token_lengths(
    texts: list[str],
    tokenizer: Any,
    batch_size: int = 2048,
) -> list[int]:
    """Measure full token lengths (including special tokens) without truncation."""
    lengths: list[int] = []
    prev_verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            encoded = tokenizer(
                batch,
                truncation=False,
                padding=False,
                return_attention_mask=False,
                return_length=True,
            )
            if "length" in encoded:
                lengths.extend(int(x) for x in encoded["length"])
            else:
                lengths.extend(len(ids) for ids in encoded["input_ids"])
    finally:
        hf_logging.set_verbosity(prev_verbosity)
    return lengths


def _assign_length_group(words: int, p33: float, p67: float) -> str:
    if words <= p33:
        return "short"
    if words <= p67:
        return "medium"
    return "long"


def _stratified_subset_indices(
    groups: list[str],
    target_size: int,
    rng: np.random.Generator,
) -> set[int]:
    """Select stratified indices preserving short/medium/long proportions."""
    total = len(groups)
    if target_size >= total:
        return set(range(total))
    if target_size <= 0:
        return set()

    by_group: dict[str, list[int]] = defaultdict(list)
    for idx, g in enumerate(groups):
        by_group[g].append(idx)

    # Proportional allocation with remainder distributed deterministically
    raw_alloc = {g: (len(idxs) / total) * target_size for g, idxs in by_group.items()}
    alloc = {g: int(np.floor(v)) for g, v in raw_alloc.items()}
    remainder = target_size - sum(alloc.values())
    if remainder > 0:
        order = sorted(
            by_group.keys(),
            key=lambda g: (raw_alloc[g] - alloc[g], len(by_group[g]), g),
            reverse=True,
        )
        for g in order[:remainder]:
            alloc[g] += 1

    selected: set[int] = set()
    for g in sorted(by_group.keys()):
        idxs = by_group[g]
        k = min(alloc[g], len(idxs))
        if k > 0:
            chosen = rng.choice(idxs, size=k, replace=False)
            selected.update(int(x) for x in chosen)
    return selected


def run_prepare(
    output_dir: Path,
    seed: int = DEFAULT_SEED,
    model_name: str = DEFAULT_MODEL_NAME,
    max_input_length: int = DEFAULT_MAX_INPUT_LENGTH,
    max_target_length: int = DEFAULT_MAX_TARGET_LENGTH,
    smoke: bool = False,
    max_train_samples: int | None = None,
    max_val_samples: int | None = None,
    max_test_samples: int | None = None,
) -> dict[str, Any]:
    """Execute dataset validation, audit, deduplication, and split assignment."""
    if smoke:
        max_train_samples = 64 if max_train_samples is None else max_train_samples
        max_val_samples = 16 if max_val_samples is None else max_val_samples
        max_test_samples = 16 if max_test_samples is None else max_test_samples

    manifest_path = DATASET_DIR / "manifest.json"
    manifest = read_json(manifest_path)
    ds = datasets.load_from_disk(str(DATASET_DIR))

    expected_splits = manifest["spec"]["splits"]
    if list(ds.keys()) != expected_splits:
        raise ValueError(f"Split mismatch: {list(ds.keys())} != {expected_splits}")

    split_infos: dict[str, Any] = {}
    initial_schema: dict[str, Any] = {}
    for split_name in expected_splits:
        info = read_json(DATASET_DIR / split_name / "dataset_info.json")
        split_infos[split_name] = info
        actual_rows = ds[split_name].num_rows
        manifest_rows = manifest["rows"][split_name]
        info_rows = info["splits"][split_name]["num_examples"]
        if not (actual_rows == manifest_rows == info_rows):
            raise ValueError(
                f"Row count mismatch for {split_name}: disk={actual_rows}, "
                f"manifest={manifest_rows}, info={info_rows}"
            )
        actual_cols = set(ds[split_name].column_names)
        expected_cols = {"document", "summary", "id"}
        if actual_cols != expected_cols:
            raise ValueError(
                f"Columns mismatch for {split_name}: {actual_cols} != {expected_cols}"
            )
        initial_schema[split_name] = {
            "num_rows": actual_rows,
            "features": {k: str(v) for k, v in ds[split_name].features.items()},
        }

    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

    # Pass 1: inspect every row across splits
    rows_by_split: dict[str, list[dict[str, Any]]] = {}
    id_occurrences: dict[str, list[tuple[str, int]]] = defaultdict(list)
    doc_key_occurrences: dict[str, list[tuple[str, int, str, str]]] = defaultdict(list)

    empty_counts: dict[str, dict[str, int]] = {}
    for split_name in expected_splits:
        split_ds = ds[split_name]
        ids = split_ds["id"]
        docs = split_ds["document"]
        sums = split_ds["summary"]

        empty_id = 0
        empty_doc = 0
        empty_sum = 0
        split_rows: list[dict[str, Any]] = []
        model_inputs: list[str] = []
        clean_summaries: list[str] = []

        for idx, (raw_id, raw_doc, raw_sum) in enumerate(zip(ids, docs, sums)):
            eid = str(raw_id).strip() if raw_id is not None else ""
            doc_clean = normalize_whitespace(raw_doc)
            sum_clean = normalize_whitespace(raw_sum)
            doc_key = canonical_doc_key(raw_doc)

            if not eid:
                empty_id += 1
            if not doc_clean:
                empty_doc += 1
            if not sum_clean:
                empty_sum += 1

            is_valid = bool(eid and doc_clean and sum_clean)
            if eid:
                id_occurrences[eid].append((split_name, idx))
            if is_valid:
                doc_key_occurrences[doc_key].append((split_name, idx, eid, sum_clean))

            model_inputs.append(format_model_input(doc_clean, model_name))
            clean_summaries.append(sum_clean)

            split_rows.append(
                {
                    "source_split": split_name,
                    "row_index": idx,
                    "example_id": eid if eid else f"{split_name}_row_{idx}",
                    "has_empty_id": not bool(eid),
                    "has_empty_document": not bool(doc_clean),
                    "has_empty_summary": not bool(sum_clean),
                    "doc_key": doc_key,
                    "sum_clean": sum_clean,
                    "source_words": word_count(doc_clean),
                    "summary_words": word_count(sum_clean),
                    "summary_sentences": count_sentences(sum_clean) if sum_clean else 0,
                }
            )

        src_tok_lens = _batch_token_lengths(model_inputs, tokenizer)
        sum_tok_lens = _batch_token_lengths(clean_summaries, tokenizer)
        for r, st_len, tt_len in zip(split_rows, src_tok_lens, sum_tok_lens):
            r["source_tokens"] = st_len if not r["has_empty_document"] else 0
            r["summary_tokens"] = tt_len if not r["has_empty_summary"] else 0
            r["source_truncated"] = bool(r["source_tokens"] > max_input_length)
            r["lost_tokens"] = max(0, r["source_tokens"] - max_input_length)

        rows_by_split[split_name] = split_rows
        empty_counts[split_name] = {
            "empty_id": empty_id,
            "empty_document": empty_doc,
            "empty_summary": empty_sum,
        }

    # Audit ID duplicates and canonical document duplicates
    within_split_dup_ids = {
        s: len(rows_by_split[s]) - len({r["example_id"] for r in rows_by_split[s]})
        for s in expected_splits
    }
    cross_split_dup_ids = sum(
        1 for occs in id_occurrences.values() if len({s for s, _ in occs}) > 1
    )

    dup_doc_groups = {k: v for k, v in doc_key_occurrences.items() if len(v) > 1}
    cross_split_dup_groups = {
        k: v for k, v in dup_doc_groups.items() if len({x[0] for x in v}) > 1
    }
    conflicting_ref_groups = {
        k: v for k, v in dup_doc_groups.items() if len({x[3] for x in v}) > 1
    }
    cross_split_conflicting_ref_groups = {
        k: v for k, v in cross_split_dup_groups.items() if len({x[3] for x in v}) > 1
    }

    # Determine kept IDs with priority: test > validation > train
    priority_rank = {"test": 0, "validation": 1, "train": 2}
    best_split_for_id: dict[str, tuple[str, int]] = {}
    for eid, occs in id_occurrences.items():
        best_split_for_id[eid] = min(occs, key=lambda x: (priority_rank[x[0]], x[1]))

    test_doc_keys = {
        r["doc_key"]
        for r in rows_by_split["test"]
        if not (r["has_empty_id"] or r["has_empty_document"] or r["has_empty_summary"])
        and best_split_for_id[r["example_id"]] == ("test", r["row_index"])
    }
    val_doc_keys = {
        r["doc_key"]
        for r in rows_by_split["validation"]
        if not (r["has_empty_id"] or r["has_empty_document"] or r["has_empty_summary"])
        and best_split_for_id[r["example_id"]] == ("validation", r["row_index"])
        and r["doc_key"] not in test_doc_keys
    }

    seen_train_doc_keys: dict[str, str] = {}
    exclusion_reasons: dict[str, Counter[str]] = {s: Counter() for s in expected_splits}

    for split_name in ["test", "validation", "train"]:
        for r in rows_by_split[split_name]:
            if r["has_empty_id"]:
                r["base_valid"] = False
                r["reason"] = "empty_id"
            elif r["has_empty_document"]:
                r["base_valid"] = False
                r["reason"] = "empty_document"
            elif r["has_empty_summary"]:
                r["base_valid"] = False
                r["reason"] = "empty_summary"
            elif best_split_for_id[r["example_id"]] != (split_name, r["row_index"]):
                r["base_valid"] = False
                r["reason"] = "duplicate_id"
            elif split_name in ("validation", "train") and r["doc_key"] in test_doc_keys:
                r["base_valid"] = False
                r["reason"] = "cross_split_duplicate_in_test"
            elif split_name == "train" and r["doc_key"] in val_doc_keys:
                r["base_valid"] = False
                r["reason"] = "cross_split_duplicate_in_validation"
            elif split_name == "train" and r["doc_key"] in seen_train_doc_keys:
                r["base_valid"] = False
                if seen_train_doc_keys[r["doc_key"]] != r["sum_clean"]:
                    r["reason"] = "intra_train_duplicate_conflicting_summary"
                else:
                    r["reason"] = "intra_train_duplicate_same_summary"
            else:
                r["base_valid"] = True
                r["reason"] = None
                if split_name == "train":
                    seen_train_doc_keys[r["doc_key"]] = r["sum_clean"]

            if not r["base_valid"]:
                exclusion_reasons[split_name][r["reason"]] += 1

    # Derive doc-length tercile boundaries ONLY from valid train rows (no leakage!)
    valid_train_words = [
        r["source_words"] for r in rows_by_split["train"] if r["base_valid"]
    ]
    p33_words = round(float(np.percentile(valid_train_words, 33.3333)), 2)
    p67_words = round(float(np.percentile(valid_train_words, 66.6667)), 2)

    for split_name in expected_splits:
        for r in rows_by_split[split_name]:
            r["doc_length_group"] = _assign_length_group(
                r["source_words"], p33_words, p67_words
            )

    # Apply deterministic subsetting if requested
    rng = np.random.default_rng(seed)
    subset_limits = {
        "train": max_train_samples,
        "validation": max_val_samples,
        "test": max_test_samples,
    }
    for split_name in expected_splits:
        valid_indices = [
            i for i, r in enumerate(rows_by_split[split_name]) if r["base_valid"]
        ]
        limit = subset_limits[split_name]
        if limit is not None and limit < len(valid_indices):
            if split_name == "train":
                chosen_pos = set(
                    int(x) for x in rng.choice(valid_indices, size=limit, replace=False)
                )
            else:
                valid_groups = [
                    rows_by_split[split_name][i]["doc_length_group"]
                    for i in valid_indices
                ]
                chosen_local = _stratified_subset_indices(valid_groups, limit, rng)
                chosen_pos = {valid_indices[loc] for loc in chosen_local}

            subset_reason = (
                "deterministic_train_subset"
                if split_name == "train"
                else "deterministic_eval_subset"
            )
            for i in valid_indices:
                if i not in chosen_pos:
                    rows_by_split[split_name][i]["role"] = "excluded"
                    rows_by_split[split_name][i]["reason"] = subset_reason
                    exclusion_reasons[split_name][subset_reason] += 1
                else:
                    rows_by_split[split_name][i]["role"] = split_name
        else:
            for i in valid_indices:
                rows_by_split[split_name][i]["role"] = split_name

        for r in rows_by_split[split_name]:
            if not r["base_valid"]:
                r["role"] = "excluded"

    # Compute audit statistics on post-cleaning valid rows (before subsetting) AND active role rows
    split_stats: dict[str, Any] = {}
    role_ids: dict[str, list[str]] = {s: [] for s in expected_splits}
    assignment_rows: list[dict[str, Any]] = []

    for split_name in expected_splits:
        all_rows = rows_by_split[split_name]
        valid_rows = [r for r in all_rows if r["base_valid"]]
        active_rows = [r for r in all_rows if r["role"] == split_name]
        role_ids[split_name] = [r["example_id"] for r in active_rows]

        trunc_rows = [r for r in valid_rows if r["source_truncated"]]
        lost_all = [r["lost_tokens"] for r in valid_rows]
        lost_trunc = [r["lost_tokens"] for r in trunc_rows]
        one_sent_refs = sum(1 for r in valid_rows if r["summary_sentences"] == 1)

        group_counts_valid = dict(
            Counter(r["doc_length_group"] for r in valid_rows)
        )
        group_counts_active = dict(
            Counter(r["doc_length_group"] for r in active_rows)
        )

        split_stats[split_name] = {
            "initial_rows": len(all_rows),
            "valid_after_cleaning_rows": len(valid_rows),
            "final_selected_rows": len(active_rows),
            "excluded_rows": len(all_rows) - len(active_rows),
            "exclusion_reasons": dict(exclusion_reasons[split_name]),
            "empty_or_invalid": empty_counts[split_name],
            "within_split_duplicate_ids": within_split_dup_ids[split_name],
            "doc_length_group_counts_valid": group_counts_valid,
            "doc_length_group_counts_selected": group_counts_active,
            "document_words_valid": _compute_numeric_stats(
                [r["source_words"] for r in valid_rows]
            ),
            "summary_words_valid": _compute_numeric_stats(
                [r["summary_words"] for r in valid_rows]
            ),
            "document_tokens_valid": _compute_numeric_stats(
                [r["source_tokens"] for r in valid_rows]
            ),
            "summary_tokens_valid": _compute_numeric_stats(
                [r["summary_tokens"] for r in valid_rows]
            ),
            "one_sentence_reference_count": one_sent_refs,
            "one_sentence_reference_rate_pct": round(
                (one_sent_refs / len(valid_rows) * 100.0) if valid_rows else 0.0, 2
            ),
            "truncation": {
                "max_input_length": max_input_length,
                "truncated_count_valid": len(trunc_rows),
                "truncated_pct_valid": round(
                    (len(trunc_rows) / len(valid_rows) * 100.0) if valid_rows else 0.0, 2
                ),
                "truncated_count_selected": sum(
                    1 for r in active_rows if r["source_truncated"]
                ),
                "truncated_pct_selected": round(
                    (
                        sum(1 for r in active_rows if r["source_truncated"])
                        / len(active_rows)
                        * 100.0
                    )
                    if active_rows
                    else 0.0,
                    2,
                ),
                "lost_tokens_all_valid": _compute_numeric_stats(lost_all),
                "lost_tokens_truncated_only": _compute_numeric_stats(lost_trunc),
            },
        }

        for r in all_rows:
            assignment_rows.append(
                {
                    "source_split": r["source_split"],
                    "row_index": r["row_index"],
                    "example_id": r["example_id"],
                    "role": r["role"],
                    "reason": r["reason"],
                    "doc_length_group": r["doc_length_group"],
                    "source_words": r["source_words"],
                    "summary_words": r["summary_words"],
                    "source_tokens": r["source_tokens"],
                    "summary_tokens": r["summary_tokens"],
                    "source_truncated": r["source_truncated"],
                }
            )

    splits_dir = ensure_dir(output_dir / "splits")
    assignments_path = splits_dir / "assignments.jsonl"
    write_jsonl(assignments_path, assignment_rows)

    split_manifest = {
        "seed": seed,
        "smoke": smoke,
        "subset_limits": subset_limits,
        "model_name": model_name,
        "max_input_length": max_input_length,
        "max_target_length": max_target_length,
        "doc_length_boundaries_words": {
            "source": "train_valid_terciles",
            "short_max_inclusive": p33_words,
            "medium_max_inclusive": p67_words,
        },
        "selected_counts": {s: len(role_ids[s]) for s in expected_splits},
        "selected_id_hashes": {s: hash_id_list(role_ids[s]) for s in expected_splits},
    }
    write_json(splits_dir / "split_manifest.json", split_manifest)

    data_audit = {
        "environment": get_environment_info(),
        "source": {
            "repo": manifest["spec"]["repo"],
            "config": split_infos["train"].get("config_name", "default"),
            "revision": manifest["revision"],
            "downloaded_at_utc": manifest.get("downloaded_at_utc"),
            "local_dataset_path": str(DATASET_DIR),
        },
        "schema": initial_schema,
        "sentence_segmentation_rule": SENTENCE_SEGMENTATION_RULE,
        "tokenizer_config": {
            "model_name": model_name,
            "tokenizer_class": tokenizer.__class__.__name__,
            "vocab_size": tokenizer.vocab_size,
            "max_input_length": max_input_length,
            "max_target_length": max_target_length,
            "input_prefix": "summarize: " if "t5" in model_name.lower() else "",
        },
        "duplication_and_leakage_audit": {
            "canonical_key_rule": "Unicode NFKC normalization + collapsed whitespace",
            "cross_split_duplicate_ids": cross_split_dup_ids,
            "non_empty_duplicate_doc_groups": len(dup_doc_groups),
            "non_empty_duplicate_doc_rows": sum(len(v) for v in dup_doc_groups.values()),
            "cross_split_duplicate_doc_groups": len(cross_split_dup_groups),
            "conflicting_summary_doc_groups": len(conflicting_ref_groups),
            "cross_split_conflicting_summary_groups": len(
                cross_split_conflicting_ref_groups
            ),
            "filtering_policy": [
                "Exclude rows with empty id, empty document, or empty summary.",
                "Prioritize test > validation > train for cross-split identical canonical documents.",
                "Preserve all valid test rows; exclude cross-split copies from validation and train.",
                "Within train, keep first valid occurrence of canonical document and exclude subsequent duplicates (logging same vs conflicting summaries).",
            ],
        },
        "doc_length_boundaries_words": split_manifest["doc_length_boundaries_words"],
        "subset_config": {
            "seed": seed,
            "smoke": smoke,
            "limits": subset_limits,
            "eval_sampling_strategy": "stratified by train-derived doc_length_group terciles",
        },
        "splits": split_stats,
        "artifacts": {
            "assignments_jsonl": str(assignments_path),
            "split_manifest_json": str(splits_dir / "split_manifest.json"),
        },
    }
    write_json(output_dir / "data_audit.json", data_audit)
    return data_audit
