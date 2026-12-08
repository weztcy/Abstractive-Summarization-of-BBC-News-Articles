"""Stage `train`: Lead-1 baseline, seq2seq fine-tuning, and validation decoding selection."""

from __future__ import annotations

import csv
import shutil
import time
from pathlib import Path
from typing import Any

import datasets
import numpy as np
import torch
from torch.utils.data import Dataset as TorchDataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)
from transformers.utils import logging as hf_logging

from src.config import (
    DATASET_DIR,
    DEFAULT_MAX_INPUT_LENGTH,
    DEFAULT_MAX_TARGET_LENGTH,
    DEFAULT_SEED,
    ensure_dir,
    get_environment_info,
    hash_id_list,
    read_json,
    read_jsonl,
    set_seed,
    write_json,
)
from src.metrics import evaluate_predictions
from src.model_io import SavedSummarizer, predict_lead1_batch
from src.text_utils import (
    SENTENCE_SEGMENTATION_RULE,
    format_model_input,
    normalize_whitespace,
)

EXPERIMENT_COLUMNS = [
    "experiment_id",
    "stage",
    "model_name",
    "checkpoint",
    "decoding_strategy",
    "num_beams",
    "max_new_tokens",
    "min_new_tokens",
    "no_repeat_ngram_size",
    "learning_rate",
    "effective_batch_size",
    "epochs",
    "train_samples",
    "val_samples",
    "seed",
    "duration_sec",
    "val_rouge1",
    "val_rouge2",
    "val_rougeL",
    "val_one_sentence_rate",
    "val_avg_pred_words",
    "status",
    "notes",
]


class TokenizedSeq2SeqDataset(TorchDataset):
    """Pre-tokenized seq2seq dataset backed by Python lists for dynamic batch padding."""

    def __init__(self, input_ids: list[list[int]], attention_mask: list[list[int]], labels: list[list[int]]) -> None:
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = labels

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, idx: int) -> dict[str, list[int]]:
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


def _load_role_records(output_dir: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any], dict[str, Any]]:
    audit = read_json(output_dir / "data_audit.json")
    manifest = read_json(output_dir / "splits" / "split_manifest.json")
    assignments = read_jsonl(output_dir / "splits" / "assignments.jsonl")

    ds = datasets.load_from_disk(str(DATASET_DIR))
    by_role: dict[str, list[dict[str, Any]]] = {"train": [], "validation": [], "test": []}

    for row in assignments:
        role = row["role"]
        if role not in by_role:
            continue
        raw = ds[row["source_split"]][int(row["row_index"])]
        by_role[role].append(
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

    for role in ("train", "validation", "test"):
        expected_hash = manifest["selected_id_hashes"][role]
        actual_hash = hash_id_list(r["example_id"] for r in by_role[role])
        if actual_hash != expected_hash:
            raise ValueError(
                f"Split integrity check failed for role={role}: hash mismatch!"
            )

    return by_role, audit, manifest


def _tokenize_records(
    records: list[dict[str, Any]],
    tokenizer: Any,
    model_name: str,
    max_input_length: int,
    max_target_length: int,
    batch_size: int = 1024,
) -> TokenizedSeq2SeqDataset:
    input_ids: list[list[int]] = []
    attention_mask: list[list[int]] = []
    labels: list[list[int]] = []

    prev_verbosity = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        for start in range(0, len(records), batch_size):
            chunk = records[start : start + batch_size]
            src_texts = [format_model_input(r["document_clean"], model_name) for r in chunk]
            tgt_texts = [r["summary_clean"] for r in chunk]
            enc = tokenizer(
                src_texts,
                max_length=max_input_length,
                truncation=True,
                padding=False,
            )
            dec = tokenizer(
                text_target=tgt_texts,
                max_length=max_target_length,
                truncation=True,
                padding=False,
            )
            input_ids.extend(enc["input_ids"])
            attention_mask.extend(enc["attention_mask"])
            labels.extend(dec["input_ids"])
    finally:
        hf_logging.set_verbosity(prev_verbosity)

    return TokenizedSeq2SeqDataset(input_ids, attention_mask, labels)


def _write_experiments_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EXPERIMENT_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in EXPERIMENT_COLUMNS})


def _generate_in_batches(
    summarizer: SavedSummarizer,
    documents: list[str],
    batch_size: int = 16,
    decoding_override: dict[str, Any] | None = None,
) -> list[str]:
    preds: list[str] = []
    for start in range(0, len(documents), batch_size):
        chunk = documents[start : start + batch_size]
        out = summarizer.generate_batch(chunk, decoding_override=decoding_override)
        preds.extend(item["summary"] for item in out)
    return preds


def run_train(
    output_dir: Path,
    seed: int = DEFAULT_SEED,
    model_name: str | None = None,
    epochs: float = 2.0,
    learning_rate: float = 3e-5,
    batch_size: int = 4,
    grad_accum: int = 4,
    eval_batch_size: int = 16,
    warmup_ratio: float = 0.05,
    weight_decay: float = 0.01,
    early_stopping_patience: int = 2,
    save_steps_ratio: float = 0.25,
) -> dict[str, Any]:
    """Train Lead-1 baseline and fine-tune encoder-decoder, selecting decoding on validation."""
    set_seed(seed)
    by_role, audit, split_manifest = _load_role_records(output_dir)

    resolved_model_name = model_name or split_manifest["model_name"]
    max_input_length = int(split_manifest.get("max_input_length", DEFAULT_MAX_INPUT_LENGTH))
    max_target_length = int(split_manifest.get("max_target_length", DEFAULT_MAX_TARGET_LENGTH))

    train_records = by_role["train"]
    val_records = by_role["validation"]
    if not train_records or not val_records:
        raise ValueError("Train and validation splits must be non-empty after prepare.")

    # Auto-adjust LR default for T5 if user kept BART default and passed T5 model
    if "t5" in resolved_model_name.lower() and learning_rate == 3e-5:
        learning_rate = 3e-4

    models_dir = ensure_dir(output_dir / "models")
    training_dir = ensure_dir(output_dir / "training")
    checkpoints_dir = ensure_dir(training_dir / "checkpoints")

    experiments: list[dict[str, Any]] = []

    # 1. Save & validate deterministic Lead-1 baseline
    t0 = time.perf_counter()
    lead1_dir = ensure_dir(models_dir / "lead1")
    lead1_config = {
        "model_name": "lead1",
        "type": "extractive_deterministic_baseline",
        "preprocessing": "Unicode NFKC normalization + whitespace collapse (preserve names, numbers, punctuation)",
        "sentence_segmentation_rule": SENTENCE_SEGMENTATION_RULE,
        "fallback_rule": "Return full cleaned non-empty document if segmentation yields no split.",
    }
    write_json(lead1_dir / "config.json", lead1_config)

    val_docs = [r["document_clean"] for r in val_records]
    val_targets = [r["summary_clean"] for r in val_records]
    val_ids = [r["example_id"] for r in val_records]
    val_groups = [r["doc_length_group"] for r in val_records]
    val_trunc = [r["source_truncated"] for r in val_records]
    val_sw = [r["source_words"] for r in val_records]
    val_st = [r["source_tokens"] for r in val_records]

    lead1_val_preds = predict_lead1_batch(val_docs)
    lead1_val_summary, _ = evaluate_predictions(
        ids=val_ids,
        targets=val_targets,
        predictions=lead1_val_preds,
        doc_length_groups=val_groups,
        source_truncated_flags=val_trunc,
        source_words=val_sw,
        source_tokens=val_st,
        model_name="lead1",
        split_name="validation",
    )
    lead1_dur = round(time.perf_counter() - t0, 2)

    experiments.append(
        {
            "experiment_id": "exp_00_lead1_baseline",
            "stage": "baseline_validation",
            "model_name": "lead1",
            "checkpoint": "deterministic_rule",
            "decoding_strategy": "first_sentence",
            "num_beams": 0,
            "max_new_tokens": 0,
            "min_new_tokens": 0,
            "no_repeat_ngram_size": 0,
            "learning_rate": 0.0,
            "effective_batch_size": 0,
            "epochs": 0,
            "train_samples": len(train_records),
            "val_samples": len(val_records),
            "seed": seed,
            "duration_sec": lead1_dur,
            "val_rouge1": lead1_val_summary["overall"]["rouge1"],
            "val_rouge2": lead1_val_summary["overall"]["rouge2"],
            "val_rougeL": lead1_val_summary["overall"]["rougeL"],
            "val_one_sentence_rate": lead1_val_summary["overall"]["one_sentence_rate"],
            "val_avg_pred_words": lead1_val_summary["overall"]["avg_pred_words"],
            "status": "completed",
            "notes": "Deterministic Lead-1 extractive baseline on validation",
        }
    )

    # 2. Fine-tune compact pretrained encoder-decoder
    tokenizer = AutoTokenizer.from_pretrained(resolved_model_name, use_fast=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(resolved_model_name)
    base_revision = getattr(model.config, "_commit_hash", None)

    train_dataset = _tokenize_records(
        train_records, tokenizer, resolved_model_name, max_input_length, max_target_length
    )
    val_dataset = _tokenize_records(
        val_records, tokenizer, resolved_model_name, max_input_length, max_target_length
    )

    use_cuda = torch.cuda.is_available()
    use_bf16 = bool(use_cuda and torch.cuda.is_bf16_supported())
    use_fp16 = bool(use_cuda and not use_bf16)

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        padding=True,
        pad_to_multiple_of=8 if (use_bf16 or use_fp16) else None,
        label_pad_token_id=-100,
    )

    effective_batch = batch_size * grad_accum
    steps_per_epoch = max(1, int(np.ceil(len(train_dataset) / effective_batch)))
    total_steps = max(1, int(np.ceil(steps_per_epoch * epochs)))
    warmup_steps = int(round(total_steps * warmup_ratio))

    if total_steps >= 20:
        eval_steps = max(5, int(round(total_steps * save_steps_ratio)))
        eval_strategy = "steps"
        save_strategy = "steps"
        save_steps = eval_steps
    else:
        eval_strategy = "epoch"
        save_strategy = "epoch"
        eval_steps = None
        save_steps = None

    training_args_kwargs: dict[str, Any] = {
        "output_dir": str(checkpoints_dir),
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": eval_batch_size,
        "gradient_accumulation_steps": grad_accum,
        "learning_rate": learning_rate,
        "lr_scheduler_type": "linear",
        "warmup_steps": warmup_steps,
        "weight_decay": weight_decay,
        "optim": "adamw_torch",
        "bf16": use_bf16,
        "fp16": use_fp16,
        "eval_strategy": eval_strategy,
        "save_strategy": save_strategy,
        "save_total_limit": 2,
        "load_best_model_at_end": True,
        "metric_for_best_model": "eval_loss",
        "greater_is_better": False,
        "logging_steps": max(1, total_steps // 20),
        "report_to": "none",
        "seed": seed,
        "data_seed": seed,
        "dataloader_num_workers": 0,
        "predict_with_generate": False,
        "disable_tqdm": False,
    }
    if eval_steps is not None:
        training_args_kwargs["eval_steps"] = eval_steps
        training_args_kwargs["save_steps"] = save_steps

    training_args = Seq2SeqTrainingArguments(**training_args_kwargs)

    callbacks = []
    if early_stopping_patience > 0:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=early_stopping_patience))

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        data_collator=data_collator,
        callbacks=callbacks,
    )

    t_train_start = time.perf_counter()
    train_result = trainer.train()
    train_dur = round(time.perf_counter() - t_train_start, 2)

    best_ckpt = trainer.state.best_model_checkpoint or str(checkpoints_dir / "final")
    best_eval_loss = trainer.state.best_metric
    actual_steps = trainer.state.global_step
    stopped_early = bool(actual_steps < total_steps)

    # Save the best model temporarily into candidate dir for decoding comparison
    candidate_dir = ensure_dir(training_dir / "best_checkpoint_export")
    trainer.save_model(str(candidate_dir))
    tokenizer.save_pretrained(str(candidate_dir))

    preprocessing_config = {
        "base_model_name": resolved_model_name,
        "base_model_revision": base_revision,
        "normalization": "Unicode NFKC + whitespace collapse",
        "input_prefix": "summarize: " if "t5" in resolved_model_name.lower() else "",
        "max_input_length": max_input_length,
        "max_target_length": max_target_length,
        "source_truncation": "longest_first (right truncation)",
        "target_truncation": "longest_first (right truncation)",
        "padding": "dynamic per batch via DataCollatorForSeq2Seq; target pad_id=-100 ignored in loss",
    }
    write_json(candidate_dir / "preprocessing_config.json", preprocessing_config)
    write_json(
        candidate_dir / "decoding_config.json",
        {"num_beams": 1, "do_sample": False, "max_new_tokens": 48, "min_new_tokens": 8, "no_repeat_ngram_size": 3},
    )

    # Release trainer GPU memory before decoding sweeps
    del trainer, model
    if use_cuda:
        torch.cuda.empty_cache()

    train_note = f"best_ckpt={Path(best_ckpt).name}, best_eval_loss={best_eval_loss:.4f}" if best_eval_loss is not None else "training completed"
    if stopped_early:
        train_note += f", early_stopped_at_step={actual_steps}/{total_steps}"

    experiments.append(
        {
            "experiment_id": "exp_01_seq2seq_finetune",
            "stage": "training",
            "model_name": resolved_model_name,
            "checkpoint": Path(best_ckpt).name,
            "decoding_strategy": "loss_optimization",
            "num_beams": 0,
            "max_new_tokens": max_target_length,
            "min_new_tokens": 0,
            "no_repeat_ngram_size": 0,
            "learning_rate": learning_rate,
            "effective_batch_size": effective_batch,
            "epochs": round(float(train_result.metrics.get("epoch", epochs)), 3),
            "train_samples": len(train_records),
            "val_samples": len(val_records),
            "seed": seed,
            "duration_sec": train_dur,
            "val_rouge1": "",
            "val_rouge2": "",
            "val_rougeL": "",
            "val_one_sentence_rate": "",
            "val_avg_pred_words": "",
            "status": "early_stopped" if stopped_early else "completed",
            "notes": train_note,
        }
    )

    # 3. Compare decoding strategies on validation
    summarizer = SavedSummarizer(candidate_dir)
    decoding_candidates = [
        {
            "experiment_id": "exp_02_decode_greedy_len40",
            "strategy": "greedy_len40",
            "num_beams": 1,
            "do_sample": False,
            "max_new_tokens": 40,
            "min_new_tokens": 8,
            "no_repeat_ngram_size": 3,
            "length_penalty": 1.0,
        },
        {
            "experiment_id": "exp_03_decode_beam2_len40",
            "strategy": "beam2_len40",
            "num_beams": 2,
            "do_sample": False,
            "max_new_tokens": 40,
            "min_new_tokens": 8,
            "no_repeat_ngram_size": 3,
            "length_penalty": 1.0,
        },
        {
            "experiment_id": "exp_04_decode_beam4_len40",
            "strategy": "beam4_len40",
            "num_beams": 4,
            "do_sample": False,
            "max_new_tokens": 40,
            "min_new_tokens": 8,
            "no_repeat_ngram_size": 3,
            "length_penalty": 1.0,
        },
        {
            "experiment_id": "exp_05_decode_beam4_len56_lp08",
            "strategy": "beam4_len56_lp08",
            "num_beams": 4,
            "do_sample": False,
            "max_new_tokens": 56,
            "min_new_tokens": 8,
            "no_repeat_ngram_size": 3,
            "length_penalty": 0.8,
        },
    ]

    candidate_results: list[dict[str, Any]] = []
    for cand in decoding_candidates:
        t_dec = time.perf_counter()
        preds = _generate_in_batches(
            summarizer,
            val_docs,
            batch_size=eval_batch_size,
            decoding_override=cand,
        )
        dec_dur = round(time.perf_counter() - t_dec, 2)
        val_summary, _ = evaluate_predictions(
            ids=val_ids,
            targets=val_targets,
            predictions=preds,
            doc_length_groups=val_groups,
            source_truncated_flags=val_trunc,
            source_words=val_sw,
            source_tokens=val_st,
            model_name=resolved_model_name,
            split_name="validation",
        )
        overall = val_summary["overall"]
        experiments.append(
            {
                "experiment_id": cand["experiment_id"],
                "stage": "decoding_validation",
                "model_name": resolved_model_name,
                "checkpoint": Path(best_ckpt).name,
                "decoding_strategy": cand["strategy"],
                "num_beams": cand["num_beams"],
                "max_new_tokens": cand["max_new_tokens"],
                "min_new_tokens": cand["min_new_tokens"],
                "no_repeat_ngram_size": cand["no_repeat_ngram_size"],
                "learning_rate": learning_rate,
                "effective_batch_size": effective_batch,
                "epochs": round(float(train_result.metrics.get("epoch", epochs)), 3),
                "train_samples": len(train_records),
                "val_samples": len(val_records),
                "seed": seed,
                "duration_sec": dec_dur,
                "val_rouge1": overall["rouge1"],
                "val_rouge2": overall["rouge2"],
                "val_rougeL": overall["rougeL"],
                "val_one_sentence_rate": overall["one_sentence_rate"],
                "val_avg_pred_words": overall["avg_pred_words"],
                "status": "completed",
                "notes": f"Validation decoding sweep: {cand['strategy']}",
            }
        )
        candidate_results.append(
            {
                "candidate": cand,
                "validation_metrics": val_summary,
                "duration_sec": dec_dur,
            }
        )

    # Select best decoding configuration by validation ROUGE-L (tie-break: 1-sent rate, ROUGE-1)
    best_entry = max(
        candidate_results,
        key=lambda x: (
            x["validation_metrics"]["overall"]["rougeL"],
            x["validation_metrics"]["overall"]["one_sentence_rate"],
            x["validation_metrics"]["overall"]["rouge1"],
        ),
    )
    winning_cand = best_entry["candidate"]

    # Export selected model to outputs/models/selected_model
    selected_dir = models_dir / "selected_model"
    if selected_dir.exists():
        shutil.rmtree(selected_dir)
    shutil.copytree(candidate_dir, selected_dir)

    winning_decoding_config = {
        "strategy": winning_cand["strategy"],
        "num_beams": winning_cand["num_beams"],
        "do_sample": winning_cand["do_sample"],
        "max_new_tokens": winning_cand["max_new_tokens"],
        "min_new_tokens": winning_cand["min_new_tokens"],
        "no_repeat_ngram_size": winning_cand["no_repeat_ngram_size"],
        "length_penalty": winning_cand["length_penalty"],
    }
    write_json(selected_dir / "decoding_config.json", winning_decoding_config)

    # Clean up temporary checkpoints & export dir? Keep selection metadata clean; remove large checkpoints to save disk or keep only final selected_model
    if checkpoints_dir.exists():
        shutil.rmtree(checkpoints_dir)
    if candidate_dir.exists():
        shutil.rmtree(candidate_dir)

    _write_experiments_csv(training_dir / "experiments.csv", experiments)

    selection_info = {
        "selection_criterion": "Maximum validation ROUGE-L F1 (tie-breakers: one_sentence_rate, ROUGE-1)",
        "selected_model_id": f"{resolved_model_name} ({winning_cand['strategy']})",
        "base_model_name": resolved_model_name,
        "base_model_revision": base_revision,
        "selected_checkpoint": Path(best_ckpt).name,
        "best_eval_loss": round(float(best_eval_loss), 4) if best_eval_loss is not None else None,
        "training_steps_completed": actual_steps,
        "training_steps_planned": total_steps,
        "stopped_early": stopped_early,
        "decoding_config": winning_decoding_config,
        "lead1_validation_metrics": lead1_val_summary,
        "selected_validation_metrics": best_entry["validation_metrics"],
        "all_decoding_candidates": [
            {
                "strategy": item["candidate"]["strategy"],
                "num_beams": item["candidate"]["num_beams"],
                "max_new_tokens": item["candidate"]["max_new_tokens"],
                "rouge1": item["validation_metrics"]["overall"]["rouge1"],
                "rouge2": item["validation_metrics"]["overall"]["rouge2"],
                "rougeL": item["validation_metrics"]["overall"]["rougeL"],
                "one_sentence_rate": item["validation_metrics"]["overall"]["one_sentence_rate"],
                "avg_pred_words": item["validation_metrics"]["overall"]["avg_pred_words"],
            }
            for item in candidate_results
        ],
        "rationale": (
            f"Selected {resolved_model_name} with decoding '{winning_cand['strategy']}' "
            f"(num_beams={winning_cand['num_beams']}, max_new_tokens={winning_cand['max_new_tokens']}) "
            f"achieving validation ROUGE-L={best_entry['validation_metrics']['overall']['rougeL']} "
            f"(vs Lead-1 ROUGE-L={lead1_val_summary['overall']['rougeL']}) and "
            f"1-sentence compliance={best_entry['validation_metrics']['overall']['one_sentence_rate']}%."
        ),
    }
    write_json(training_dir / "selection.json", selection_info)

    effective_config = {
        "seed": seed,
        "environment": get_environment_info(),
        "data_source": audit["source"],
        "split_manifest": split_manifest,
        "preprocessing": preprocessing_config,
        "training_hyperparameters": {
            "optimizer": "adamw_torch",
            "learning_rate": learning_rate,
            "lr_scheduler_type": "linear",
            "warmup_steps": warmup_steps,
            "weight_decay": weight_decay,
            "per_device_train_batch_size": batch_size,
            "gradient_accumulation_steps": grad_accum,
            "effective_batch_size": effective_batch,
            "epochs_configured": epochs,
            "early_stopping_patience": early_stopping_patience,
            "precision": "bf16" if use_bf16 else ("fp16" if use_fp16 else "fp32"),
            "actual_steps": actual_steps,
            "train_duration_sec": train_dur,
        },
        "decoding_config": winning_decoding_config,
        "models_saved": {
            "lead1": str(lead1_dir),
            "selected_model": str(selected_dir),
        },
    }
    write_json(output_dir / "effective_config.json", effective_config)

    del summarizer
    if use_cuda:
        torch.cuda.empty_cache()

    return selection_info
