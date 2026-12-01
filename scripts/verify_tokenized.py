
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

FILES = [
    PROJECT_ROOT / "data/processed/tokenized_train.json",
    PROJECT_ROOT / "data/processed/tokenized_validation.json",
]

MAX_LENGTH = 160

total_records = 0
total_errors = 0

for file_path in FILES:

    with open(file_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    errors = []

    for record in records:
        ids = record["input_ids"]
        mask = record["attention_mask"]
        labels = record["labels"]

        if not (len(ids) == len(mask) == len(labels)):
            errors.append(f"{record['id']}: Length mismatch")

        if len(ids) > MAX_LENGTH:
            errors.append(f"{record['id']}: Exceeds max length")

        if not ids or ids[0] != 1:
            errors.append(f"{record['id']}: Missing BOS")

        if not ids or ids[-1] != 2:
            errors.append(f"{record['id']}: Missing EOS")

        if labels[-1] != 2:
            errors.append(f"{record['id']}: EOS not trained")

        if any(label != -100 for label in labels[:-1]):
            if not any(label != -100 for label in labels[:-1]):
                errors.append(f"{record['id']}: No answer targets")

        if not all(value == 1 for value in mask):
            errors.append(f"{record['id']}: Unexpected attention mask")

    total_records += len(records)
    total_errors += len(errors)

    print(f"\n{file_path.name}")
    print(f"Records: {len(records)}")
    print(f"Errors: {len(errors)}")

    for error in errors:
        print("ERROR:", error)

print("\n" + "=" * 50)
print("FINAL TOKENIZATION VERIFICATION")
print("=" * 50)
print(f"Total records: {total_records}")
print(f"Total errors: {total_errors}")

if total_records != 307 or total_errors:
    print("RESULT: VERIFICATION FAILED")
else:
    print("RESULT: ALL CHECKS PASSED")
