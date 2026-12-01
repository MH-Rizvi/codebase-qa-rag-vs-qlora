
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path


# --------------------------------------------------
# PATHS AND CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MCQ_INPUT = PROJECT_ROOT / "data" / "mcq" / "mcq_test_raw.json"
CHUNKS_INPUT = PROJECT_ROOT / "data" / "chunks" / "knowledge_chunks.json"
MCQ_OUTPUT = PROJECT_ROOT / "data" / "mcq" / "mcq_test.json"

EXPECTED_TOTAL = 60

EXPECTED_PART_COUNTS = {
    1: 10,
    2: 12,
    3: 13,
    4: 10,
    5: 9,
    6: 6,
}

OPTIONS = ["A", "B", "C", "D"]
RANDOM_SEED = 42


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def normalize_text(text):
    """Normalize text for duplicate detection."""
    return re.sub(r"\s+", " ", text.strip().lower())


def load_json(path):
    """Load a JSON file."""
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path, data):
    """Save JSON without modifying the original input."""
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
        file.write("\n")

    temporary_path.replace(path)


def validate_source_section(record, chunk):
    """
    Check whether the MCQ's source section is represented
    in the referenced knowledge chunk.

    Returns None when the metadata is unavailable for
    a reliable comparison.
    """
    mcq_section = str(record["source_section"]).strip()

    candidates = []

    for field in ("source_section", "source_sections"):
        value = chunk.get(field)

        if isinstance(value, list):
            candidates.extend(str(item).strip() for item in value)
        elif value is not None:
            candidates.append(str(value).strip())

    if not candidates:
        return None

    for candidate in candidates:
        if candidate == mcq_section:
            return True

        if (
            candidate.startswith(mcq_section + ".")
            or mcq_section.startswith(candidate + ".")
        ):
            return True

    return False


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

def validate_dataset(records, chunks):
    errors = []
    warnings = []

    if not isinstance(records, list):
        return ["MCQ dataset must be a JSON list."], warnings

    if len(records) != EXPECTED_TOTAL:
        errors.append(
            f"Expected {EXPECTED_TOTAL} records, found {len(records)}."
        )

    chunk_lookup = {
        chunk.get("chunk_id"): chunk
        for chunk in chunks
        if isinstance(chunk, dict) and chunk.get("chunk_id")
    }

    seen_ids = set()
    seen_questions = set()
    part_counts = Counter()

    required_fields = {
        "id",
        "question",
        "options",
        "correct_answer",
        "explanation",
        "source_chunk_id",
        "source_section",
        "source_part",
    }

    for index, record in enumerate(records, start=1):

        location = f"Record {index}"

        if not isinstance(record, dict):
            errors.append(f"{location}: record is not a JSON object.")
            continue

        missing = required_fields - set(record.keys())

        if missing:
            errors.append(
                f"{location}: missing fields: {sorted(missing)}"
            )
            continue

        # ID validation
        expected_id = f"MCQ_{index:05d}"

        if record["id"] != expected_id:
            errors.append(
                f"{location}: expected ID {expected_id}, "
                f"found {record['id']}."
            )

        if record["id"] in seen_ids:
            errors.append(f"{location}: duplicate ID {record['id']}.")

        seen_ids.add(record["id"])

        # Text validation
        for field in ("question", "explanation", "source_section"):
            if not isinstance(record[field], str) or not record[field].strip():
                errors.append(
                    f"{record['id']}: {field} is empty or invalid."
                )

        # Question duplicate detection
        if isinstance(record["question"], str):
            normalized = normalize_text(record["question"])

            if normalized in seen_questions:
                errors.append(
                    f"{record['id']}: duplicate question detected."
                )

            seen_questions.add(normalized)

        # Options validation
        options = record["options"]

        if not isinstance(options, dict):
            errors.append(f"{record['id']}: options must be an object.")
            continue

        if set(options.keys()) != set(OPTIONS):
            errors.append(
                f"{record['id']}: options must contain exactly A, B, C, D."
            )
            continue

        for key, value in options.items():
            if not isinstance(value, str) or not value.strip():
                errors.append(
                    f"{record['id']}: option {key} is empty or invalid."
                )

        normalized_options = [
            normalize_text(value) for value in options.values()
            if isinstance(value, str)
        ]

        if len(normalized_options) != len(set(normalized_options)):
            errors.append(
                f"{record['id']}: duplicate option text detected."
            )

        if record["correct_answer"] not in OPTIONS:
            errors.append(
                f"{record['id']}: invalid correct_answer."
            )

        # Source chunk validation
        chunk_id = record["source_chunk_id"]

        if chunk_id not in chunk_lookup:
            errors.append(
                f"{record['id']}: source chunk {chunk_id} not found."
            )
        else:
            chunk = chunk_lookup[chunk_id]

            if chunk.get("source_part") != record["source_part"]:
                errors.append(
                    f"{record['id']}: source_part does not match "
                    f"chunk {chunk_id}."
                )

            section_valid = validate_source_section(record, chunk)

            if section_valid is False:
                warnings.append(
                    f"{record['id']}: source_section "
                    f"{record['source_section']} could not be matched "
                    f"to chunk {chunk_id}."
                )

        # Source part validation
        part = record["source_part"]

        if not isinstance(part, int) or isinstance(part, bool) or part not in EXPECTED_PART_COUNTS:
            errors.append(
                f"{record['id']}: invalid source_part {part}."
            )
        else:
            part_counts[part] += 1

    # Part distribution
    for part, expected_count in EXPECTED_PART_COUNTS.items():
        actual_count = part_counts[part]

        if actual_count != expected_count:
            errors.append(
                f"Part {part}: expected {expected_count} MCQs, "
                f"found {actual_count}."
            )

    return errors, warnings


# --------------------------------------------------
# BALANCE CORRECT ANSWER POSITIONS
# --------------------------------------------------

def balance_answer_positions(records):
    """
    Shuffle option positions while preserving the correct answer.

    For 60 records, each letter will be correct exactly 15 times.
    """
    rng = random.Random(RANDOM_SEED)

    total = len(records)
    base_count, remainder = divmod(total, len(OPTIONS))

    target_letters = []

    for index, letter in enumerate(OPTIONS):
        count = base_count + (1 if index < remainder else 0)
        target_letters.extend([letter] * count)

    rng.shuffle(target_letters)

    balanced_records = []

    for record, new_correct_letter in zip(records, target_letters):

        old_options = record["options"]
        old_correct_letter = record["correct_answer"]

        correct_text = old_options[old_correct_letter]

        distractors = [
            old_options[key]
            for key in OPTIONS
            if key != old_correct_letter
        ]

        rng.shuffle(distractors)

        remaining_letters = [
            letter for letter in OPTIONS
            if letter != new_correct_letter
        ]

        rng.shuffle(remaining_letters)

        new_options = {
            new_correct_letter: correct_text
        }

        for letter, distractor in zip(remaining_letters, distractors):
            new_options[letter] = distractor

        # Maintain A-D ordering in the saved JSON object.
        record["options"] = {
            letter: new_options[letter]
            for letter in OPTIONS
        }

        record["correct_answer"] = new_correct_letter

        balanced_records.append(record)

    return balanced_records


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 55)
    print("MCQ DATASET VERIFICATION")
    print("=" * 55)

    if not MCQ_INPUT.exists():
        print(f"ERROR: MCQ file not found: {MCQ_INPUT}")
        sys.exit(1)

    if not CHUNKS_INPUT.exists():
        print(f"ERROR: Knowledge chunks file not found: {CHUNKS_INPUT}")
        sys.exit(1)

    try:
        records = load_json(MCQ_INPUT)
        chunks = load_json(CHUNKS_INPUT)
    except (json.JSONDecodeError, OSError) as error:
        print(f"ERROR loading files: {error}")
        sys.exit(1)

    if not isinstance(chunks, list):
        print("ERROR: knowledge_chunks.json must contain a JSON list.")
        sys.exit(1)

    print(f"\nLoaded MCQs: {len(records)}")
    print(f"Loaded knowledge chunks: {len(chunks)}")

    errors, warnings = validate_dataset(records, chunks)

    print("\nVALIDATION RESULTS")
    print("-" * 55)

    if warnings:
        print("\nWarnings:")
        for warning in warnings:
            print(f"  WARNING: {warning}")

    if errors:
        print("\nErrors:")
        for error in errors:
            print(f"  ERROR: {error}")

        print("\nRESULT: VALIDATION FAILED")
        print("No finalized dataset was created.")
        sys.exit(1)

    print("Record structure: PASS")
    print("IDs: PASS")
    print("Questions and options: PASS")
    print("Correct-answer keys: PASS")
    print("Source chunk references: PASS")
    print("Source-part distribution: PASS")
    print("Duplicate questions: PASS")

    # Balance answers only after validation passes.
    final_records = balance_answer_positions(records)

    answer_counts = Counter(
        record["correct_answer"]
        for record in final_records
    )

    # Final safety check
    if sum(answer_counts.values()) != EXPECTED_TOTAL:
        print("\nERROR: Answer balancing verification failed.")
        sys.exit(1)

    save_json(MCQ_OUTPUT, final_records)

    print("\nANSWER DISTRIBUTION")
    print("-" * 55)

    for letter in OPTIONS:
        count = answer_counts[letter]
        percentage = count / len(final_records) * 100
        print(f"Option {letter}: {count:2d} ({percentage:.1f}%)")

    print("\nPART DISTRIBUTION")
    print("-" * 55)

    final_part_counts = Counter(
        record["source_part"]
        for record in final_records
    )

    for part in sorted(EXPECTED_PART_COUNTS):
        print(
            f"Part {part}: "
            f"{final_part_counts[part]} MCQs"
        )

    print("\n" + "=" * 55)
    print("RESULT: ALL CHECKS PASSED")
    print(f"Final dataset: {MCQ_OUTPUT.relative_to(PROJECT_ROOT)}")
    print("=" * 55)


if __name__ == "__main__":
    main()
