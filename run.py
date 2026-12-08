"""CLI entry point for the BBC News (XSum) abstractive summarization pipeline."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.config import (
    DEFAULT_MAX_INPUT_LENGTH,
    DEFAULT_MAX_TARGET_LENGTH,
    DEFAULT_MODEL_NAME,
    DEFAULT_SEED,
    resolve_output_dir,
)


def _build_parser() -> argparse.ArgumentParser:
    shared_output = argparse.ArgumentParser(add_help=False)
    shared_output.add_argument(
        "--output-dir",
        default=argparse.SUPPRESS,
        help="Output root directory (default: outputs). Can be passed before or after subcommand.",
    )

    parser = argparse.ArgumentParser(
        description="Abstractive Summarization of BBC News Articles (XSum) Pipeline",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs",
        help="Global output root directory relative to project root (default: outputs).",
    )

    subparsers = parser.add_subparsers(dest="command", required=True)

    # prepare
    p_prep = subparsers.add_parser(
        "prepare",
        parents=[shared_output],
        help="Verify local dataset, audit duplicates/truncation, and build split assignments.",
    )
    p_prep.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (default: 42).")
    p_prep.add_argument(
        "--model-name",
        default=DEFAULT_MODEL_NAME,
        help=f"Base tokenizer/model checkpoint for token audit (default: {DEFAULT_MODEL_NAME}).",
    )
    p_prep.add_argument(
        "--max-input-length",
        type=int,
        default=DEFAULT_MAX_INPUT_LENGTH,
        help=f"Encoder input token limit (default: {DEFAULT_MAX_INPUT_LENGTH}).",
    )
    p_prep.add_argument(
        "--max-target-length",
        type=int,
        default=DEFAULT_MAX_TARGET_LENGTH,
        help=f"Decoder target token limit (default: {DEFAULT_MAX_TARGET_LENGTH}).",
    )
    p_prep.add_argument(
        "--smoke",
        action="store_true",
        help="Use deterministic smoke-run subset (64 train, 16 validation, 16 test).",
    )
    p_prep.add_argument("--max-train-samples", type=int, default=None, help="Optional deterministic train subset size.")
    p_prep.add_argument("--max-val-samples", type=int, default=None, help="Optional stratified validation subset size.")
    p_prep.add_argument("--max-test-samples", type=int, default=None, help="Optional stratified test subset size.")

    # train
    p_train = subparsers.add_parser(
        "train",
        parents=[shared_output],
        help="Run Lead-1 baseline, fine-tune encoder-decoder, and select decoding on validation.",
    )
    p_train.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Random seed (default: 42).")
    p_train.add_argument("--model-name", default=None, help="Override base model name from prepare.")
    p_train.add_argument("--epochs", type=float, default=2.0, help="Number of fine-tuning epochs (default: 2.0).")
    p_train.add_argument("--learning-rate", type=float, default=3e-5, help="Learning rate (default: 3e-5 for BART, auto 3e-4 for T5).")
    p_train.add_argument("--batch-size", type=int, default=4, help="Per-device train batch size (default: 4).")
    p_train.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (default: 4).")
    p_train.add_argument("--eval-batch-size", type=int, default=16, help="Per-device eval/generation batch size (default: 16).")
    p_train.add_argument("--early-stopping-patience", type=int, default=3, help="Early stopping patience in eval intervals (default: 3).")

    # evaluate
    p_eval = subparsers.add_parser(
        "evaluate",
        parents=[shared_output],
        help="Evaluate locked Lead-1 and selected model on identical test IDs.",
    )
    p_eval.add_argument("--eval-batch-size", type=int, default=16, help="Generation batch size (default: 16).")

    # predict
    p_pred = subparsers.add_parser(
        "predict",
        parents=[shared_output],
        help="Run batch inference on a JSONL file using the saved selected model.",
    )
    p_pred.add_argument("--input", required=True, help="Input JSONL path containing {'document': ...} objects.")
    p_pred.add_argument("--output", required=True, help="Output JSONL path for predicted summaries.")
    p_pred.add_argument("--batch-size", type=int, default=16, help="Inference batch size (default: 16).")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    output_dir: Path = resolve_output_dir(args.output_dir)

    if args.command == "prepare":
        from src.prepare import run_prepare

        audit = run_prepare(
            output_dir=output_dir,
            seed=args.seed,
            model_name=args.model_name,
            max_input_length=args.max_input_length,
            max_target_length=args.max_target_length,
            smoke=args.smoke,
            max_train_samples=args.max_train_samples,
            max_val_samples=args.max_val_samples,
            max_test_samples=args.max_test_samples,
        )
        print(
            json.dumps(
                {
                    "status": "ok",
                    "command": "prepare",
                    "output_dir": str(output_dir),
                    "selected_counts": {
                        s: audit["splits"][s]["final_selected_rows"]
                        for s in ("train", "validation", "test")
                    },
                },
                indent=2,
            )
        )
        return 0

    if args.command == "train":
        from src.train import run_train

        selection = run_train(
            output_dir=output_dir,
            seed=args.seed,
            model_name=args.model_name,
            epochs=args.epochs,
            learning_rate=args.learning_rate,
            batch_size=args.batch_size,
            grad_accum=args.grad_accum,
            eval_batch_size=args.eval_batch_size,
            early_stopping_patience=args.early_stopping_patience,
        )
        print(
            json.dumps(
                {
                    "status": "ok",
                    "command": "train",
                    "output_dir": str(output_dir),
                    "selected_model_id": selection["selected_model_id"],
                    "val_rougeL_selected": selection["selected_validation_metrics"]["overall"]["rougeL"],
                    "val_rougeL_lead1": selection["lead1_validation_metrics"]["overall"]["rougeL"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "evaluate":
        from src.evaluate import run_evaluate

        final_metrics = run_evaluate(
            output_dir=output_dir,
            eval_batch_size=args.eval_batch_size,
        )
        print(
            json.dumps(
                {
                    "status": "ok",
                    "command": "evaluate",
                    "output_dir": str(output_dir),
                    "test_lead1": final_metrics["test_results"]["lead1"]["overall"],
                    "test_selected_model": final_metrics["test_results"]["selected_model"]["overall"],
                },
                indent=2,
            )
        )
        return 0

    if args.command == "predict":
        from src.predict import run_predict

        try:
            preds = run_predict(
                output_dir=output_dir,
                input_path=args.input,
                output_path=args.output,
                batch_size=args.batch_size,
            )
        except (FileNotFoundError, ValueError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1
        print(
            json.dumps(
                {
                    "status": "ok",
                    "command": "predict",
                    "output_dir": str(output_dir),
                    "count": len(preds),
                    "output_path": str(args.output),
                },
                indent=2,
            )
        )
        return 0

    parser.error(f"Unknown command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
