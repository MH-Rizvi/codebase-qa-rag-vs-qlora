
import json
import random
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = PROJECT_ROOT / "data" / "qa" / "qa_pairs_cleaned.json"
TRAIN_FILE = PROJECT_ROOT / "data" / "qa" / "train.json"
VALIDATION_FILE = PROJECT_ROOT / "data" / "qa" / "validation.json"

# Split configuration
TRAIN_RATIO = 0.90
RANDOM_SEED = 42


def main():
    print("=" * 45)
    print("TRAIN / VALIDATION DATASET SPLIT")
    print("=" * 45)

    # Load the cleaned Q&A dataset
    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError("Input dataset must be a JSON list.")

    total_records = len(records)

    if total_records == 0:
        raise ValueError("Input dataset is empty.")

    # Check that every record has a unique ID
    ids = [record.get("id") for record in records]

    if None in ids or len(ids) != len(set(ids)):
        raise ValueError("Missing or duplicate record IDs detected.")

    # Shuffle reproducibly
    shuffled_records = records.copy()
    rng = random.Random(RANDOM_SEED)
    rng.shuffle(shuffled_records)

    # Calculate split sizes
    train_size = int(total_records * TRAIN_RATIO)

    train_records = shuffled_records[:train_size]
    validation_records = shuffled_records[train_size:]

    # Save training dataset
    with open(TRAIN_FILE, "w", encoding="utf-8") as file:
        json.dump(train_records, file, indent=2, ensure_ascii=False)

    # Save validation dataset
    with open(VALIDATION_FILE, "w", encoding="utf-8") as file:
        json.dump(validation_records, file, indent=2, ensure_ascii=False)

    # Verify the split
    train_ids = {record["id"] for record in train_records}
    validation_ids = {record["id"] for record in validation_records}

    assert len(train_records) + len(validation_records) == total_records
    assert train_ids.isdisjoint(validation_ids)
    assert train_ids | validation_ids == set(ids)

    print(f"\nOriginal records:       {total_records}")
    print(f"Training records:       {len(train_records)}")
    print(f"Validation records:     {len(validation_records)}")
    print(f"Random seed:            {RANDOM_SEED}")

    print("\nOutput files:")
    print(f"Training:   {TRAIN_FILE}")
    print(f"Validation: {VALIDATION_FILE}")

    print("\nRESULT: ALL SPLIT CHECKS PASSED")


if __name__ == "__main__":
    main()
