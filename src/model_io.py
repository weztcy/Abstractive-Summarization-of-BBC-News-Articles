"""Shared model loading, preprocessing, truncation tracking, and generation helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from src.config import read_json
from src.text_utils import (
    count_sentences,
    extract_lead1,
    format_model_input,
    normalize_whitespace,
)


def load_lead1_config(models_dir: Path) -> dict[str, Any]:
    """Load Lead-1 baseline configuration from outputs/models/lead1."""
    cfg_path = models_dir / "lead1" / "config.json"
    return read_json(cfg_path)


def predict_lead1_batch(documents: list[str]) -> list[str]:
    """Run deterministic Lead-1 baseline on a batch of raw documents."""
    return [extract_lead1(doc) for doc in documents]


class SavedSummarizer:
    """Wrapper around the saved encoder-decoder model and preprocessing/decoding artifacts."""

    def __init__(self, model_dir: Path, device: str | None = None) -> None:
        self.model_dir = model_dir
        self.preprocessing_config = read_json(model_dir / "preprocessing_config.json")
        self.decoding_config = read_json(model_dir / "decoding_config.json")
        self.base_model_name = self.preprocessing_config["base_model_name"]
        self.max_input_length = int(self.preprocessing_config["max_input_length"])
        self.max_target_length = int(self.preprocessing_config["max_target_length"])

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir), use_fast=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(str(model_dir))
        self.model.to(self.device)
        self.model.eval()

    def count_input_tokens_and_truncation(self, documents: list[str]) -> list[dict[str, Any]]:
        """Apply identical preprocessing and check token count against max_input_length."""
        formatted = [
            format_model_input(doc, self.base_model_name) for doc in documents
        ]
        encoded = self.tokenizer(
            formatted,
            truncation=False,
            padding=False,
            return_attention_mask=False,
            return_length=True,
        )
        lengths = (
            [int(x) for x in encoded["length"]]
            if "length" in encoded
            else [len(ids) for ids in encoded["input_ids"]]
        )
        results: list[dict[str, Any]] = []
        for cleaned, tok_len in zip(formatted, lengths):
            results.append(
                {
                    "formatted_input": cleaned,
                    "source_tokens": tok_len,
                    "source_truncated": bool(tok_len > self.max_input_length),
                }
            )
        return results

    @torch.inference_mode()
    def generate_batch(
        self,
        documents: list[str],
        decoding_override: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        """Preprocess, encode with truncation, generate summaries, and return metadata."""
        meta = self.count_input_tokens_and_truncation(documents)
        formatted = [m["formatted_input"] for m in meta]

        inputs = self.tokenizer(
            formatted,
            max_length=self.max_input_length,
            truncation=True,
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        cfg = dict(self.decoding_config)
        if decoding_override:
            cfg.update(decoding_override)

        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(cfg.get("max_new_tokens", self.max_target_length)),
            "min_new_tokens": int(cfg.get("min_new_tokens", 8)),
            "num_beams": int(cfg.get("num_beams", 4)),
            "do_sample": bool(cfg.get("do_sample", False)),
            "no_repeat_ngram_size": int(cfg.get("no_repeat_ngram_size", 3)),
            "early_stopping": bool(cfg.get("num_beams", 4) > 1),
        }
        if gen_kwargs["num_beams"] > 1:
            gen_kwargs["length_penalty"] = float(cfg.get("length_penalty", 1.0))

        use_amp = self.device.startswith("cuda")
        amp_dtype = (
            torch.bfloat16
            if (use_amp and torch.cuda.is_bf16_supported())
            else torch.float16
        )
        if use_amp:
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                output_ids = self.model.generate(**inputs, **gen_kwargs)
        else:
            output_ids = self.model.generate(**inputs, **gen_kwargs)

        decoded = self.tokenizer.batch_decode(
            output_ids, skip_special_tokens=True, clean_up_tokenization_spaces=True
        )
        outputs: list[dict[str, Any]] = []
        for m, raw_summary in zip(meta, decoded):
            summary = normalize_whitespace(raw_summary)
            outputs.append(
                {
                    "summary": summary,
                    "source_truncated": m["source_truncated"],
                    "source_tokens": m["source_tokens"],
                    "max_input_length": self.max_input_length,
                    "sentence_count": count_sentences(summary),
                }
            )
        return outputs
