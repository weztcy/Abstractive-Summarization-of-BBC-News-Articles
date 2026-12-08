"""ROUGE and output-quality metric computation helpers."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
from rouge_score import rouge_scorer

from src.config import ROUGE_METRICS, ROUGE_SCALE, ROUNDING_DECIMALS
from src.text_utils import count_sentences, word_count


def create_rouge_scorer(use_stemmer: bool = True) -> rouge_scorer.RougeScorer:
    """Create a deterministic ROUGE-1, ROUGE-2, ROUGE-L scorer."""
    return rouge_scorer.RougeScorer(list(ROUGE_METRICS), use_stemmer=use_stemmer)


def score_pair(
    reference: str,
    prediction: str,
    scorer: rouge_scorer.RougeScorer | None = None,
) -> dict[str, float]:
    """Compute F1 ROUGE-1, ROUGE-2, ROUGE-L on the 0-100 scale for one pair."""
    active_scorer = scorer or create_rouge_scorer(use_stemmer=True)
    scores = active_scorer.score(reference or "", prediction or "")
    return {
        metric: round(scores[metric].fmeasure * 100.0, ROUNDING_DECIMALS)
        for metric in ROUGE_METRICS
    }


def compute_aggregate_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate ROUGE F1, length, 1-sentence compliance, and empty-output rate."""
    n = len(records)
    if n == 0:
        return {
            "count": 0,
            "rouge1": None,
            "rouge2": None,
            "rougeL": None,
            "avg_pred_words": None,
            "avg_target_words": None,
            "one_sentence_rate": None,
            "empty_output_rate": None,
            "scale": ROUGE_SCALE,
            "rounding_decimals": ROUNDING_DECIMALS,
        }

    r1 = float(np.mean([r["rouge1"] for r in records]))
    r2 = float(np.mean([r["rouge2"] for r in records]))
    rl = float(np.mean([r["rougeL"] for r in records]))
    pred_words = float(np.mean([r["pred_words"] for r in records]))
    target_words = float(np.mean([r["target_words"] for r in records]))
    one_sent = float(np.mean([1.0 if r["pred_sentences"] == 1 else 0.0 for r in records]))
    empty_rate = float(np.mean([1.0 if r["pred_words"] == 0 else 0.0 for r in records]))

    return {
        "count": n,
        "rouge1": round(r1, ROUNDING_DECIMALS),
        "rouge2": round(r2, ROUNDING_DECIMALS),
        "rougeL": round(rl, ROUNDING_DECIMALS),
        "avg_pred_words": round(pred_words, ROUNDING_DECIMALS),
        "avg_target_words": round(target_words, ROUNDING_DECIMALS),
        "one_sentence_rate": round(one_sent * 100.0, ROUNDING_DECIMALS),
        "empty_output_rate": round(empty_rate * 100.0, ROUNDING_DECIMALS),
        "scale": ROUGE_SCALE,
        "rounding_decimals": ROUNDING_DECIMALS,
    }


def compute_grouped_metrics(
    records: list[dict[str, Any]],
    group_key: str,
    expected_groups: list[str] | None = None,
) -> dict[str, dict[str, Any]]:
    """Compute metrics grouped by a categorical field, recording empty groups."""
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        buckets[str(rec.get(group_key, "unknown"))].append(rec)

    keys = expected_groups if expected_groups is not None else sorted(buckets.keys())
    grouped: dict[str, dict[str, Any]] = {}
    for key in keys:
        group_rows = buckets.get(key, [])
        grouped[key] = compute_aggregate_metrics(group_rows)
    for key in sorted(buckets.keys()):
        if key not in grouped:
            grouped[key] = compute_aggregate_metrics(buckets[key])
    return grouped


def evaluate_predictions(
    ids: list[str],
    targets: list[str],
    predictions: list[str],
    doc_length_groups: list[str],
    source_truncated_flags: list[bool],
    source_words: list[int],
    source_tokens: list[int],
    model_name: str,
    split_name: str,
    use_stemmer: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Score a full set of predictions and return aggregate + per-example rows."""
    scorer = create_rouge_scorer(use_stemmer=use_stemmer)
    per_example: list[dict[str, Any]] = []

    for eid, target, pred, group, trunc, sw, st in zip(
        ids,
        targets,
        predictions,
        doc_length_groups,
        source_truncated_flags,
        source_words,
        source_tokens,
    ):
        pair_scores = score_pair(target, pred, scorer=scorer)
        p_words = word_count(pred)
        t_words = word_count(target)
        p_sents = count_sentences(pred)
        t_sents = count_sentences(target)
        per_example.append(
            {
                "example_id": eid,
                "model": model_name,
                "split": split_name,
                "target": target,
                "prediction": pred,
                "rouge1": pair_scores["rouge1"],
                "rouge2": pair_scores["rouge2"],
                "rougeL": pair_scores["rougeL"],
                "pred_words": p_words,
                "pred_sentences": p_sents,
                "target_words": t_words,
                "target_sentences": t_sents,
                "source_words": sw,
                "source_tokens": st,
                "source_truncated": bool(trunc),
                "doc_length_group": group,
            }
        )

    overall = compute_aggregate_metrics(per_example)
    by_length = compute_grouped_metrics(
        per_example, "doc_length_group", expected_groups=["short", "medium", "long"]
    )
    by_truncation = compute_grouped_metrics(
        per_example, "source_truncated", expected_groups=["False", "True"]
    )
    summary = {
        "model": model_name,
        "split": split_name,
        "rouge_config": {
            "metrics": list(ROUGE_METRICS),
            "score_type": "fmeasure",
            "use_stemmer": use_stemmer,
            "scale": ROUGE_SCALE,
            "rounding_decimals": ROUNDING_DECIMALS,
        },
        "overall": overall,
        "by_doc_length_group": by_length,
        "by_source_truncated": by_truncation,
    }
    return summary, per_example
