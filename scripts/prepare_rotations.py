
import json
from pathlib import Path

DATA_DIR = Path("data")
MCQ_FILE = DATA_DIR / "mcq\\mcq_test.json"

ROTATIONS = {
    "original": {
        "A": "A", "B": "B", "C": "C", "D": "D"
    },
    "rotation_1": {
        "A": "B", "B": "C", "C": "D", "D": "A"
    },
    "rotation_2": {
        "A": "C", "B": "D", "C": "A", "D": "B"
    },
    "rotation_3": {
        "A": "D", "B": "A", "C": "B", "D": "C"
    },
}


def rotate_record(record, rotation):
    new_record = record.copy()
    original_options = record["options"]

    new_options = {}
    new_correct_answer = None

    for new_letter, old_letter in rotation.items():
        new_options[new_letter] = original_options[old_letter]

        if old_letter == record["correct_answer"]:
            new_correct_answer = new_letter

    new_record["options"] = new_options
    new_record["correct_answer"] = new_correct_answer

    return new_record


def main():
    with open(MCQ_FILE, "r", encoding="utf-8") as f:
        records = json.load(f)

    assert len(records) == 60, f"Expected 60 questions, got {len(records)}"

    output_dir = DATA_DIR / "rotations"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loaded {len(records)} original questions.")
    print()

    for rotation_name, rotation in ROTATIONS.items():
        rotated_records = [
            rotate_record(record, rotation)
            for record in records
        ]

        # Validate every rotated question.
        for original, rotated in zip(records, rotated_records):
            assert set(rotated["options"]) == {"A", "B", "C", "D"}

            assert set(rotated["options"].values()) == set(
                original["options"].values()
            )

            assert (
                rotated["options"][rotated["correct_answer"]]
                == original["options"][original["correct_answer"]]
            )

        output_file = output_dir / f"{rotation_name}.json"

        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(rotated_records, f, indent=2, ensure_ascii=False)

        print(
            f"{rotation_name}: {len(rotated_records)} questions | "
            f"All validation checks passed"
        )
        print(f"Saved: {output_file}")

    print()
    print("ALL ROTATION DATASETS GENERATED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
