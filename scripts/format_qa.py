
import json
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

TRAIN_INPUT = PROJECT_ROOT / "data" / "qa" / "train_v2.json"
VALIDATION_INPUT = PROJECT_ROOT / "data" / "qa" / "validation.json"

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

TRAIN_OUTPUT = OUTPUT_DIR / "train_v2.json"
VALIDATION_OUTPUT = OUTPUT_DIR / "validation.json"


def load_records(file_path):
    with open(file_path, "r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError(f"{file_path.name} must contain a JSON list.")

    return records


def format_record(record):
    # Required fields
    required_fields = ["id", "question", "answer"]

    for field in required_fields:
        if not record.get(field):
            raise ValueError(
                f"Record {record.get('id', 'UNKNOWN')} "
                f"is missing a valid {field}."
            )

    question = record["question"].strip()
    answer = record["answer"].strip()

    # Mistral-7B-Instruct-v0.2 format
    formatted_text = (
        f"<s>[INST] @RoutAura. {question} [/INST] "
        f"{answer}</s>"
    )

    # Preserve original fields and add formatted text
    return {
        **record,
        "text": formatted_text
    }


def process_dataset(input_file, output_file):
    records = load_records(input_file)

    processed_records = [
        format_record(record)
        for record in records
    ]

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(
            processed_records,
            file,
            indent=2,
            ensure_ascii=False
        )

    return processed_records


def main():
    print("=" * 45)
    print("MISTRAL INSTRUCTION FORMAT CONVERSION")
    print("=" * 45)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Process both datasets
    train_records = process_dataset(
        TRAIN_INPUT,
        TRAIN_OUTPUT
    )

    validation_records = process_dataset(
        VALIDATION_INPUT,
        VALIDATION_OUTPUT
    )

    # Verify IDs and record counts
    train_ids = {record["id"] for record in train_records}
    validation_ids = {
        record["id"] for record in validation_records
    }

    assert train_ids.isdisjoint(validation_ids)

    for record in train_records + validation_records:
        assert record["text"].startswith("<s>[INST]")
        assert "[/INST]" in record["text"]
        assert record["text"].endswith("</s>")

    print(f"\nTraining records:   {len(train_records)}")
    print(f"Validation records: {len(validation_records)}")
    print(f"Total records:      {len(train_records) + len(validation_records)}")

    print("\nOutput files:")
    print(f"Training:   {TRAIN_OUTPUT}")
    print(f"Validation: {VALIDATION_OUTPUT}")

    print("\nRESULT: ALL FORMATTING CHECKS PASSED")

    # Display one example
    print("\n" + "=" * 45)
    print("SAMPLE FORMATTED TRAINING RECORD")
    print("=" * 45)

    print(json.dumps(
        train_records[0],
        indent=2,
        ensure_ascii=False
    ))


if __name__ == "__main__":
    main()
