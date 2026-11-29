import argparse
import csv
import importlib.metadata
import json
import platform
import re
from pathlib import Path
from typing import Any


EXPECTED_TEST_EXAMPLES = 819
ROUGE_TYPES = ("rouge1", "rouge2", "rougeL")


def clean_data(text: str) -> str:
    text = re.sub(r"\r\n", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"<.*>?", " ", text)
    return text.strip().lower()


def read_split(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as csv_file:
        reader = csv.DictReader(csv_file)
        required_columns = {"id", "dialogue", "summary"}
        if reader.fieldnames is None or not required_columns.issubset(reader.fieldnames):
            raise ValueError(
                f"{path} must contain CSV columns: "
                f"{', '.join(sorted(required_columns))}."
            )
        examples = list(reader)

    if not examples:
        raise ValueError(f"{path} contains no examples.")
    if any(not example["id"].strip() for example in examples):
        raise ValueError(f"{path} contains an empty example ID.")
    if len({example["id"] for example in examples}) != len(examples):
        raise ValueError(f"{path} contains duplicate example IDs.")
    if any(not example["summary"].strip() for example in examples):
        raise ValueError(f"{path} contains an empty reference summary.")
    return examples


def validate_split_isolation(
    train_examples: list[dict[str, str]],
    validation_examples: list[dict[str, str]],
    test_examples: list[dict[str, str]],
) -> None:
    train_ids = {example["id"] for example in train_examples}
    validation_ids = {example["id"] for example in validation_examples}
    test_ids = {example["id"] for example in test_examples}
    if train_ids & validation_ids or train_ids & test_ids or validation_ids & test_ids:
        raise ValueError("Train, validation, and test splits contain overlapping IDs.")
    if len(test_examples) != EXPECTED_TEST_EXAMPLES:
        raise ValueError(
            f"Expected the complete SAMSum test split "
            f"({EXPECTED_TEST_EXAMPLES} examples), found {len(test_examples)}."
        )


def validate_prediction_alignment(
    expected_ids: list[str], prediction_ids: list[str]
) -> None:
    if len(prediction_ids) != len(expected_ids):
        raise ValueError(
            f"Prediction count mismatch: expected {len(expected_ids)}, "
            f"received {len(prediction_ids)}."
        )
    if len(set(prediction_ids)) != len(prediction_ids):
        raise ValueError("Predictions contain duplicate example IDs.")
    if prediction_ids != expected_ids:
        raise ValueError("Prediction IDs do not match test examples in order.")


def restore_label_padding(
    label_ids: list[list[int]], pad_token_id: int
) -> list[list[int]]:
    return [
        [pad_token_id if token_id == -100 else token_id for token_id in row]
        for row in label_ids
    ]


def decode_reference_labels(
    tokenizer: Any, label_ids: list[list[int]]
) -> list[str]:
    restored_labels = restore_label_padding(label_ids, tokenizer.pad_token_id)
    return tokenizer.batch_decode(
        restored_labels,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )


def package_version(package_name: str) -> str:
    try:
        return importlib.metadata.version(package_name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate the local SAMSum summarization checkpoint with ROUGE."
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=Path("saved_summary_model"),
        help="Local fine-tuned model and tokenizer directory.",
    )
    parser.add_argument(
        "--test-csv",
        type=Path,
        default=Path("data/samsum-test.csv"),
        help="Complete held-out SAMSum test CSV.",
    )
    parser.add_argument(
        "--train-csv",
        type=Path,
        default=Path("data/samsum-train.csv"),
        help="SAMSum training CSV, used only to verify split isolation.",
    )
    parser.add_argument(
        "--validation-csv",
        type=Path,
        default=Path("data/samsum-validation.csv"),
        help="SAMSum validation CSV, used only to verify split isolation.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Number of dialogues generated together.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Inference device. Auto selects CUDA when available, otherwise CPU.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("."),
        help="Directory for rouge_results.json and rouge_predictions.csv.",
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1.")
    return args


def evaluate(args: argparse.Namespace) -> None:
    try:
        import torch
        from rouge_score import rouge_scorer, scoring
        from transformers import T5ForConditionalGeneration, T5Tokenizer
    except ImportError as error:
        raise RuntimeError(
            "Evaluation dependencies are missing. Install torch, transformers, "
            "sentencepiece, and rouge-score as described in README.md."
        ) from error

    train_examples = read_split(args.train_csv)
    validation_examples = read_split(args.validation_csv)
    test_examples = read_split(args.test_csv)
    validate_split_isolation(train_examples, validation_examples, test_examples)

    if not args.model_dir.is_dir():
        raise FileNotFoundError(f"Model checkpoint directory not found: {args.model_dir}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but CUDA is not available.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (
            args.device == "auto" and torch.cuda.is_available()
        ) else "cpu"
    )

    tokenizer = T5Tokenizer.from_pretrained(
        args.model_dir, local_files_only=True
    )
    model = T5ForConditionalGeneration.from_pretrained(
        args.model_dir, local_files_only=True
    )
    model.to(device)
    model.eval()

    scorer = rouge_scorer.RougeScorer(ROUGE_TYPES, use_stemmer=True)
    aggregator = scoring.BootstrapAggregator()
    records: list[dict[str, Any]] = []
    expected_ids = [example["id"] for example in test_examples]

    for batch_start in range(0, len(test_examples), args.batch_size):
        batch = test_examples[batch_start : batch_start + args.batch_size]
        dialogues = [clean_data(example["dialogue"]) for example in batch]
        references = [clean_data(example["summary"]) for example in batch]
        reference_tokens = tokenizer(
            references,
            padding="max_length",
            max_length=150,
            truncation=True,
        )
        decoded_references = decode_reference_labels(
            tokenizer, reference_tokens["input_ids"]
        )
        inputs = tokenizer(
            dialogues,
            padding="max_length",
            max_length=512,
            truncation=True,
            return_tensors="pt",
        )
        inputs = {name: tensor.to(device) for name, tensor in inputs.items()}

        with torch.inference_mode():
            generated_ids = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=150,
                num_beams=4,
                early_stopping=True,
                do_sample=False,
            )

        try:
            generated_summaries = tokenizer.batch_decode(
                generated_ids,
                skip_special_tokens=True,
                clean_up_tokenization_spaces=True,
            )
        except (IndexError, RuntimeError, TypeError, ValueError) as error:
            batch_ids = [example["id"] for example in batch]
            raise RuntimeError(
                f"Could not decode generated summaries for test IDs {batch_ids}."
            ) from error

        if len(generated_summaries) != len(batch):
            raise ValueError(
                f"Generation count mismatch for batch beginning at row {batch_start}."
            )
        for example, reference, prediction in zip(
            batch, decoded_references, generated_summaries
        ):
            if not prediction.strip():
                raise ValueError(
                    f"Model generated an empty summary for test ID {example['id']}."
                )
            scores = scorer.score(reference, prediction)
            aggregator.add_scores(scores)
            records.append(
                {
                    "id": example["id"],
                    "dialogue": example["dialogue"],
                    "reference_summary": reference,
                    "generated_summary": prediction,
                    **{
                        f"{metric}_f1": scores[metric].fmeasure
                        for metric in ROUGE_TYPES
                    },
                }
            )

    prediction_ids = [record["id"] for record in records]
    validate_prediction_alignment(expected_ids, prediction_ids)
    aggregate_scores = aggregator.aggregate()
    results = {
        metric: {
            "score": aggregate_scores[metric].mid.fmeasure,
            "percentage": aggregate_scores[metric].mid.fmeasure * 100,
        }
        for metric in ROUGE_TYPES
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    results_path = args.output_dir / "rouge_results.json"
    predictions_path = args.output_dir / "rouge_predictions.csv"
    metadata = {
        "model_checkpoint": str(args.model_dir.resolve()),
        "dataset": "SAMSum",
        "split": "test",
        "test_csv": str(args.test_csv.resolve()),
        "num_evaluated_examples": len(records),
        "split_validation": {
            "expected_test_examples": EXPECTED_TEST_EXAMPLES,
            "test_ids_unique": True,
            "test_ids_disjoint_from_train": True,
            "test_ids_disjoint_from_validation": True,
            "evaluated_all_test_ids_in_csv_order": True,
        },
        "generation_parameters": {
            "input_max_length": 512,
            "input_padding": "max_length",
            "input_truncation": True,
            "max_length": 150,
            "max_new_tokens": None,
            "num_beams": 4,
            "early_stopping": True,
            "do_sample": False,
            "batch_size": args.batch_size,
            "device": str(device),
        },
        "metric": {
            "implementation": "rouge-score",
            "version": package_version("rouge-score"),
            "rouge_types": list(ROUGE_TYPES),
            "use_stemmer": True,
            "lowercase": True,
            "aggregation": (
                "rouge_score.scoring.BootstrapAggregator standard corpus "
                "aggregation; reported mid F1 estimate"
            ),
        },
        "package_versions": {
            "python": platform.python_version(),
            "torch": package_version("torch"),
            "transformers": package_version("transformers"),
            "sentencepiece": package_version("sentencepiece"),
            "rouge-score": package_version("rouge-score"),
        },
        "results": results,
    }
    with results_path.open("w", encoding="utf-8") as json_file:
        json.dump(metadata, json_file, indent=2, ensure_ascii=False)
        json_file.write("\n")

    with predictions_path.open("w", encoding="utf-8", newline="") as csv_file:
        fieldnames = [
            "id",
            "dialogue",
            "reference_summary",
            "generated_summary",
            *(f"{metric}_f1" for metric in ROUGE_TYPES),
        ]
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"Evaluated {len(records)} examples from the complete SAMSum test split.")
    for metric, score in results.items():
        print(f"{metric.upper()} F1: {score['score']:.6f} ({score['percentage']:.2f}%)")
    print(f"Results: {results_path.resolve()}")
    print(f"Predictions: {predictions_path.resolve()}")


if __name__ == "__main__":
    evaluate(parse_args())
