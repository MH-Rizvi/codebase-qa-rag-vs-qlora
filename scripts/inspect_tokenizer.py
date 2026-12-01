
import json
from pathlib import Path
from statistics import mean, median
from transformers import AutoTokenizer

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_FILE = PROJECT_ROOT / "data" / "processed" / "train_v2.json"
VALIDATION_FILE = PROJECT_ROOT / "data" / "processed" / "validation.json"

REPORT_FILE = (
    PROJECT_ROOT / "data" / "processed" / "token_length_report_v2.json"
)

# Model whose tokenizer we need
MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"


def load_records(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError(f"{file_path.name} must contain a JSON list.")

    return records


def percentile(values, percentage):
    ordered = sorted(values)
    index = round((percentage / 100) * (len(ordered) - 1))
    return ordered[index]


def inspect_dataset(records, tokenizer, dataset_name):
    lengths = []
    errors = []

    for record in records:
        text = record.get("text", "")

        if not text:
            errors.append(f"{record.get('id')}: missing text")
            continue

        # We already included <s> and </s> in our formatted text.
        # Therefore, do not automatically add another pair.
        encoded = tokenizer(
            text,
            add_special_tokens=False,
            truncation=False
        )

        input_ids = encoded["input_ids"]

        lengths.append(len(input_ids))
        
        

        # Verify the sequence boundaries
        bos_count = input_ids.count(tokenizer.bos_token_id)
        eos_count = input_ids.count(tokenizer.eos_token_id)

        if bos_count != 1:
            errors.append(
                f"{record.get('id')}: expected 1 BOS token, "
                f"found {bos_count}"
            )

        if eos_count != 1:
            errors.append(
                f"{record.get('id')}: expected 1 EOS token, "
                f"found {eos_count}"
            )

    if not lengths:
        raise ValueError(f"No valid examples found in {dataset_name}.")
    
    over_160 = sum(length > 160 for length in lengths)
    over_160_percent = (over_160 / len(lengths)) * 100

    print(f"\n{dataset_name} examples exceeding 160 tokens: {over_160}")
    print(f"Percentage exceeding 160: {over_160_percent:.2f}%")

    report = {
        "dataset": dataset_name,
        "records": len(records),
        "successfully_tokenized": len(lengths),
        "average_tokens": round(mean(lengths), 2),
        "median_tokens": median(lengths),
        "p90_tokens": percentile(lengths, 90),
        "p95_tokens": percentile(lengths, 95),
        "maximum_tokens": max(lengths),
        "minimum_tokens": min(lengths),
        "errors": errors
    }

    return report


def main():
    print("=" * 50)
    print("MISTRAL TOKENIZER INSPECTION")
    print("=" * 50)

    print(f"\nLoading tokenizer: {MODEL_NAME}")

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME,
        use_fast=True
    )

    print("Tokenizer loaded successfully.")

    print(f"BOS token: {tokenizer.bos_token}")
    print(f"EOS token: {tokenizer.eos_token}")
    print(f"BOS token ID: {tokenizer.bos_token_id}")
    print(f"EOS token ID: {tokenizer.eos_token_id}")

    train_records = load_records(TRAIN_FILE)
    validation_records = load_records(VALIDATION_FILE)

    train_report = inspect_dataset(
        train_records, tokenizer, "Training"
    )

    validation_report = inspect_dataset(
        validation_records, tokenizer, "Validation"
    )

    print("\nTRAINING DATASET")
    print(json.dumps(train_report, indent=2))

    print("\nVALIDATION DATASET")
    print(json.dumps(validation_report, indent=2))

    all_errors = (
        train_report["errors"] + validation_report["errors"]
    )

    full_report = {
        "model": MODEL_NAME,
        "training": train_report,
        "validation": validation_report
    }

    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with open(REPORT_FILE, "w", encoding="utf-8") as file:
        json.dump(full_report, file, indent=2)

    print(f"\nReport saved to: {REPORT_FILE}")

    if all_errors:
        print(f"\nRESULT: {len(all_errors)} TOKENIZATION ERRORS")
        for error in all_errors[:20]:
            print(error)
        raise SystemExit(1)

    print("\nRESULT: ALL TOKENIZATION CHECKS PASSED")


if __name__ == "__main__":
    main()
