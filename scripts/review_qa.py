
import argparse
import json
import re
from collections import defaultdict
from copy import deepcopy
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


# --------------------------------------------------
# FILES AND SETTINGS
# --------------------------------------------------

INPUT_FILE = Path("data/qa/qa_pairs_merged.json")
CLEANED_FILE = Path("data/qa/qa_pairs_cleaned.json")
REPORT_FILE = Path("data/qa/qa_review_report.json")

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_THRESHOLD = 0.82

REQUIRED_FIELDS = [
    "id",
    "question",
    "answer",
    "category",
    "question_type",
    "source_part",
    "source_section",
    "source_chunk_id",
]

VALID_CATEGORIES = {
    "architecture",
    "agent_orchestration",
    "tools_and_functionality",
    "retrieval_and_embeddings",
    "database",
    "frontend_and_user_experience",
    "deployment_and_infrastructure",
    "limitations_and_design_decisions",
}

VALID_QUESTION_TYPES = {
    "factual",
    "conceptual",
    "technical",
    "comparative",
    "scenario_based",
    "limitation_aware",
}


# --------------------------------------------------
# TEXT NORMALIZATION
# --------------------------------------------------

def normalize_text(text):
    """Normalize text for exact duplicate comparisons."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", "", text)
    text = re.sub(r"\s+", " ", text)
    return text


# --------------------------------------------------
# LOAD DATASET
# --------------------------------------------------

def load_dataset():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {INPUT_FILE}"
        )

    with INPUT_FILE.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, list):
        raise ValueError("The input JSON must contain a list of Q&A records.")

    return data


# --------------------------------------------------
# VALIDATE DATASET
# --------------------------------------------------

def validate_dataset(records):
    errors = []
    warnings = []

    seen_ids = set()

    for index, record in enumerate(records):
        if not isinstance(record, dict):
            errors.append({
                "record_index": index,
                "issue": "Record is not a JSON object."
            })
            continue

        for field in REQUIRED_FIELDS:
            if field not in record:
                errors.append({
                    "record_index": index,
                    "id": record.get("id"),
                    "issue": f"Missing required field: {field}"
                })

        record_id = record.get("id")

        if not isinstance(record_id, str):
            errors.append({
                "record_index": index,
                "id": record_id,
                "issue": "ID must be a string."
            })
        else:
            if not re.fullmatch(r"QA_\d{5}", record_id):
                warnings.append({
                    "id": record_id,
                    "issue": "ID does not follow QA_00001 format."
                })

            if record_id in seen_ids:
                errors.append({
                    "id": record_id,
                    "issue": "Duplicate record ID."
                })

            seen_ids.add(record_id)

        for field in ("question", "answer"):
            value = record.get(field)

            if not isinstance(value, str) or not value.strip():
                errors.append({
                    "id": record_id,
                    "issue": f"Missing or empty {field}."
                })

        category = record.get("category")
        if category not in VALID_CATEGORIES:
            warnings.append({
                "id": record_id,
                "issue": f"Unrecognized category: {category}"
            })

        question_type = record.get("question_type")
        if question_type not in VALID_QUESTION_TYPES:
            warnings.append({
                "id": record_id,
                "issue": f"Unrecognized question_type: {question_type}"
            })

        source_part = record.get("source_part")
        if not isinstance(source_part, int) or not 1 <= source_part <= 6:
            warnings.append({
                "id": record_id,
                "issue": f"Unexpected source_part value: {source_part}"
            })

        source_chunk_id = record.get("source_chunk_id")
        if (
            not isinstance(source_chunk_id, str)
            or not re.fullmatch(r"CH_\d{4}", source_chunk_id)
        ):
            warnings.append({
                "id": record_id,
                "issue": f"Unexpected source_chunk_id: {source_chunk_id}"
            })

    return errors, warnings


# --------------------------------------------------
# EXACT DUPLICATE REMOVAL
# --------------------------------------------------

def remove_exact_duplicate_pairs(records):
    """
    Automatically remove records with identical normalized
    questions AND answers. Keep the first occurrence.
    """

    seen_pairs = {}
    kept_records = []
    removed_duplicates = []

    for record in records:
        normalized_question = normalize_text(record["question"])
        normalized_answer = normalize_text(record["answer"])

        pair_key = (normalized_question, normalized_answer)

        if pair_key in seen_pairs:
            original = seen_pairs[pair_key]

            removed_duplicates.append({
                "kept_id": original["id"],
                "removed_id": record["id"],
                "question": record["question"],
                "kept_source_chunk_id": original.get("source_chunk_id"),
                "removed_source_chunk_id": record.get("source_chunk_id"),
            })
        else:
            seen_pairs[pair_key] = record
            kept_records.append(deepcopy(record))

    return kept_records, removed_duplicates


# --------------------------------------------------
# SAME QUESTION, DIFFERENT ANSWER
# --------------------------------------------------

def find_same_question_different_answers(records):
    """
    Flag records with the same normalized question but
    different normalized answers. Nothing is removed.
    """

    question_groups = defaultdict(list)

    for record in records:
        question_key = normalize_text(record["question"])
        answer_key = normalize_text(record["answer"])

        question_groups[question_key].append({
            "id": record["id"],
            "question": record["question"],
            "answer": record["answer"],
            "normalized_answer": answer_key,
            "source_chunk_id": record.get("source_chunk_id"),
        })

    flagged = []

    for group in question_groups.values():
        distinct_answers = {
            item["normalized_answer"] for item in group
        }

        if len(group) > 1 and len(distinct_answers) > 1:
            flagged.append({
                "records": [
                    {
                        "id": item["id"],
                        "question": item["question"],
                        "answer": item["answer"],
                        "source_chunk_id": item["source_chunk_id"],
                    }
                    for item in group
                ],
                "reason": "Same normalized question has different answers."
            })

    return flagged


# --------------------------------------------------
# RENUMBER CLEANED RECORDS
# --------------------------------------------------

def renumber_records(records):
    """
    Assign sequential IDs after exact duplicate removal.
    Return a mapping so original IDs remain traceable.
    """

    id_changes = []

    for index, record in enumerate(records, start=1):
        old_id = record["id"]
        new_id = f"QA_{index:05d}"

        if old_id != new_id:
            id_changes.append({
                "original_id": old_id,
                "new_id": new_id,
            })

        record["id"] = new_id

    return id_changes


# --------------------------------------------------
# SEMANTIC NEAR-DUPLICATE DETECTION
# --------------------------------------------------

def find_near_duplicates(records, threshold):
    if len(records) < 2:
        return []

    print("\nLoading sentence embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    questions = [record["question"] for record in records]

    print(f"Generating embeddings for {len(questions)} questions...")

    embeddings = model.encode(
        questions,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    similarity_matrix = embeddings @ embeddings.T

    near_duplicates = []

    print("Checking question similarities...")

    for i in range(len(records)):
        for j in range(i + 1, len(records)):
            similarity = float(similarity_matrix[i][j])

            if similarity >= threshold:
                near_duplicates.append({
                    "id_1": records[i]["id"],
                    "question_1": records[i]["question"],
                    "source_chunk_1": records[i].get("source_chunk_id"),
                    "id_2": records[j]["id"],
                    "question_2": records[j]["question"],
                    "source_chunk_2": records[j].get("source_chunk_id"),
                    "similarity": round(similarity, 4),
                    "reason": "Questions are semantically similar; manual review required."
                })

    near_duplicates.sort(
        key=lambda item: item["similarity"],
        reverse=True,
    )

    return near_duplicates


# --------------------------------------------------
# SAVE JSON
# --------------------------------------------------

def save_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Validate, deduplicate, and review RoutAura Q&A data."
    )

    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Cosine similarity threshold for near-duplicate detection."
    )

    args = parser.parse_args()

    if not 0 < args.threshold <= 1:
        raise ValueError("Threshold must be greater than 0 and at most 1.")

    print("=" * 55)
    print("ROUTAURA Q&A DATASET REVIEW")
    print("=" * 55)

    records = load_dataset()
    original_count = len(records)

    print(f"\nLoaded records: {original_count}")

    # 1. Validate original records
    errors, warnings = validate_dataset(records)

    print(f"Validation errors: {len(errors)}")
    print(f"Validation warnings: {len(warnings)}")

    if errors:
        print("\nValidation errors found. Please fix them first.")
        save_json(REPORT_FILE, {
            "summary": {
                "original_records": original_count,
                "validation_errors": len(errors),
                "validation_warnings": len(warnings),
            },
            "validation_errors": errors,
            "validation_warnings": warnings,
        })
        print(f"Error report saved to: {REPORT_FILE}")
        return

    # 2. Identify same-question/different-answer cases
    different_answer_flags = find_same_question_different_answers(records)

    # 3. Automatically remove exact duplicate Q&A pairs
    cleaned_records, removed_duplicates = remove_exact_duplicate_pairs(
        records
    )

    print(f"\nExact duplicate pairs removed: {len(removed_duplicates)}")
    print(f"Records remaining: {len(cleaned_records)}")
    print(
        "Same question / different answer groups: "
        f"{len(different_answer_flags)}"
    )

    # 4. Renumber cleaned records
    id_changes = renumber_records(cleaned_records)

    # 5. Detect semantic near-duplicates
    near_duplicates = find_near_duplicates(
        cleaned_records,
        args.threshold,
    )

    # 6. Save cleaned dataset
    save_json(CLEANED_FILE, cleaned_records)

    # 7. Save review report
    report = {
        "summary": {
            "original_records": original_count,
            "exact_duplicate_pairs_removed": len(removed_duplicates),
            "cleaned_records": len(cleaned_records),
            "same_question_different_answer_groups": len(different_answer_flags),
            "near_duplicate_pairs": len(near_duplicates),
            "validation_errors": len(errors),
            "validation_warnings": len(warnings),
            "near_duplicate_threshold": args.threshold,
        },
        "removed_exact_duplicates": removed_duplicates,
        "same_question_different_answers": different_answer_flags,
        "near_duplicates": near_duplicates,
        "id_changes": id_changes,
        "validation_warnings": warnings,
    }

    save_json(REPORT_FILE, report)

    # 8. Print summary
    print("\n" + "=" * 55)
    print("REVIEW COMPLETED")
    print("=" * 55)

    print(f"Original records:                 {original_count}")
    print(f"Exact duplicate pairs removed:    {len(removed_duplicates)}")
    print(f"Cleaned records:                  {len(cleaned_records)}")
    print(f"Different-answer groups to review: {len(different_answer_flags)}")
    print(f"Near-duplicate pairs to review:   {len(near_duplicates)}")
    print(f"Validation warnings:              {len(warnings)}")

    print(f"\nCleaned dataset: {CLEANED_FILE}")
    print(f"Review report:   {REPORT_FILE}")


if __name__ == "__main__":
    main()
