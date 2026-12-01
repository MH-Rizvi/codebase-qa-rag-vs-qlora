"""
Build Run 002 training data from the TRAIN split only.

Input:
    data/qa/train.json  (exactly 276 raw Q&A records)

Output:
    data/qa/train_v2.json
    data/qa/augmentation_cache_v2.json

Each source Q&A produces:
    - the original question + unchanged answer
    - 3 paraphrased questions + unchanged answer

Additionally:
    - 138 MCQ examples are built from training records only
    - correct letters are balanced across A/B/C/D (35/35/34/34)
    - all records are shuffled before saving

The script never opens validation or evaluation MCQ files.

Install:
    pip install google-genai

Set GEMINI_API_KEY in the environment (or Colab Secrets).
"""

import hashlib
import json
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from dotenv import load_dotenv
load_dotenv()

# ============================================================
# CONFIGURATION
# ============================================================

DATA_DIR = Path("data/qa")

INPUT_FILE = DATA_DIR / "train.json"
OUTPUT_FILE = DATA_DIR / "train_v2.json"
CACHE_FILE = DATA_DIR / "augmentation_cache_v2.json"

EXPECTED_TRAIN_RECORDS = 276
N_PARAPHRASES = 3
N_MCQ = 138

PRIMARY_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

FALLBACK_MODELS = [
    model.strip()
    for model in os.getenv("GEMINI_FALLBACK_MODELS", "").split(",")
    if model.strip()
]

MODEL_NAMES = list(dict.fromkeys([PRIMARY_MODEL] + FALLBACK_MODELS))

SEED = 42
MAX_RETRIES = 4
RETRY_WAIT_SECONDS = 3

LETTERS = ("A", "B", "C", "D")


# ============================================================
# PROMPT
# ============================================================

GENERATION_PROMPT = """You are creating training data for a technical question-answering
assistant about the RoutAura software project.

SOURCE QUESTION:
{question}

SOURCE ANSWER (authoritative; do not change or contradict it):
{answer}

Return one JSON object with exactly these keys:

1. "paraphrases": exactly 3 different rewordings of the SOURCE QUESTION.
   Requirements:
   - Each must ask for the same information as the source question.
   - Each must be answerable completely and accurately by the unchanged source answer.
   - Do not add a new requirement, assumption, entity, or fact.
   - Do not include or reveal the source answer.
   - Keep the question natural and self-contained.

2. "distractors": exactly 3 incorrect but plausible answer choices for the
   SOURCE QUESTION.
   Requirements:
   - Each must be clearly incorrect according to the source answer.
   - Do not use a partially correct answer.
   - Keep length and style reasonably similar to the source answer.
   - Do not merely rephrase the correct answer.
   - Make the three distractors different from one another.
   - Do not include the correct answer among the distractors.

Return JSON only. No Markdown fences or commentary.
"""


# ============================================================
# HELPERS
# ============================================================

def normalize(text: str) -> str:
    """Normalize text for exact/near-exact duplicate checks."""
    return re.sub(r"\W+", " ", text.casefold(), flags=re.UNICODE).strip()


def input_fingerprint(record: dict[str, Any]) -> str:
    """Invalidate cached generation if a source question or answer changes."""
    payload = json.dumps(
        {
            "id": record["id"],
            "question": record["question"],
            "answer": record["answer"],
        },
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_suffix(path.suffix + ".tmp")
    with temp_path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    temp_path.replace(path)


def validate_source_records(records: Any) -> list[dict[str, Any]]:
    if not isinstance(records, list):
        raise ValueError("train.json must contain a JSON list.")

    if len(records) != EXPECTED_TRAIN_RECORDS:
        raise ValueError(
            f"Expected {EXPECTED_TRAIN_RECORDS} training records, found {len(records)}. "
            "Check that this is the raw TRAIN split, not the full dataset or tokenized data."
        )

    required = ("id", "question", "answer")
    seen_ids = set()

    for i, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Record {i} is not a JSON object.")

        missing = [field for field in required if field not in record]
        if missing:
            raise ValueError(f"Record {i} is missing fields: {missing}")

        for field in required:
            if not isinstance(record[field], str) or not record[field].strip():
                raise ValueError(f"Record {i} has an empty/non-string {field!r}.")

        if record["id"] in seen_ids:
            raise ValueError(f"Duplicate source ID: {record['id']}")
        seen_ids.add(record["id"])

    return records


def validate_generation(result: Any) -> tuple[bool, str]:
    if not isinstance(result, dict):
        return False, "response is not a JSON object"

    if set(result.keys()) != {"paraphrases", "distractors"}:
        return False, "response must contain exactly paraphrases and distractors"

    paraphrases = result.get("paraphrases")
    distractors = result.get("distractors")

    if not isinstance(paraphrases, list) or len(paraphrases) != N_PARAPHRASES:
        return False, f"expected exactly {N_PARAPHRASES} paraphrases"

    if not isinstance(distractors, list) or len(distractors) != 3:
        return False, "expected exactly 3 distractors"

    for label, values in (("paraphrase", paraphrases), ("distractor", distractors)):
        if not all(isinstance(x, str) and x.strip() for x in values):
            return False, f"{label}s must all be non-empty strings"

        normalized = [normalize(x) for x in values]
        if len(set(normalized)) != len(normalized):
            return False, f"duplicate {label}s within one response"

    return True, "ok"


# ============================================================
# GEMINI GENERATION + RESUMABLE CACHE
# ============================================================

def is_quota_error(error: Exception) -> bool:
    message = str(error).lower()

    quota_indicators = (
        "429",
        "resource_exhausted",
        "resource exhausted",
        "quota exceeded",
        "rate limit",
        "too many requests",
    )

    return any(indicator in message for indicator in quota_indicators)


def generate_one(
    client: genai.Client,
    record: dict[str, Any],
) -> tuple[dict[str, Any], str]:

    prompt = GENERATION_PROMPT.format(
        question=record["question"],
        answer=record["answer"],
    )

    last_error = None

    for model_index, model in enumerate(MODEL_NAMES):

        print(f"[{record['id']}] Trying model: {model}")

        for attempt in range(1, MAX_RETRIES + 1):

            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.4,
                    ),
                )

                if not response.text:
                    raise ValueError("Gemini returned an empty response.")

                result = json.loads(response.text)

                is_valid, reason = validate_generation(result)

                if not is_valid:
                    raise ValueError(f"Invalid Gemini response: {reason}")

                return result, model

            except Exception as error:
                last_error = error

                print(
                    f"[{record['id']}] Model {model}, "
                    f"attempt {attempt}/{MAX_RETRIES} failed: "
                    f"{type(error).__name__}: {error}"
                )

                if is_quota_error(error):
                    print(f"Quota/rate limit reached. Switching from {model}.")
                    break

                if attempt < MAX_RETRIES:
                    wait_seconds = min(2 ** (attempt - 1), 30)

                    print(f"Retrying in {wait_seconds} seconds...")
                    time.sleep(wait_seconds)

                else:
                    print(f"Retries exhausted for {model}.")

        if model_index < len(MODEL_NAMES) - 1:
            print("Moving to the next configured model.")

    raise RuntimeError(
        f"All configured models failed for {record['id']}. "
        f"Last error: {last_error}"
    )

def generate_all(
    client: genai.Client,
    records: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:

    cache = load_json(CACHE_FILE) if CACHE_FILE.exists() else {}

    if not isinstance(cache, dict):
        raise ValueError("Cache file is malformed. Rename/delete it and rerun.")

    completed = 0

    for index, record in enumerate(records, start=1):

        record_id = record["id"]
        fingerprint = input_fingerprint(record)

        cached = cache.get(record_id)

        if (
            isinstance(cached, dict)
            and cached.get("_input_fingerprint") == fingerprint
        ):
            cached_result = {
                "paraphrases": cached.get("paraphrases"),
                "distractors": cached.get("distractors"),
            }

            is_valid, _ = validate_generation(cached_result)

            if is_valid:
                completed += 1
                continue

        try:
            generated, successful_model = generate_one(client, record)

            cache[record_id] = {
                **generated,
                "_model_used": successful_model,
                "_input_fingerprint": fingerprint,
            }

        except Exception as exc:
            save_json(CACHE_FILE, cache)

            raise RuntimeError(
                f"Generation failed for {record_id}. "
                f"Progress is cached. Fix the issue and rerun."
            ) from exc

        completed += 1

        print(f"[{record_id}] Successfully generated using {successful_model}")

        if completed % 10 == 0 or completed == len(records):
            save_json(CACHE_FILE, cache)
            print(f"Generated/cached {completed}/{len(records)} source records.")

    save_json(CACHE_FILE, cache)

    return cache

# ============================================================
# BUILD THE MIXED TRAINING SET
# ============================================================

def build_mcq_question(question: str, options: dict[str, str]) -> str:
    """Match the body/instructions used by the existing MCQ evaluator."""
    option_lines = "\n".join(f"{letter}. {options[letter]}" for letter in LETTERS)

    return (
        "\nYou are answering a technical knowledge benchmark "
        "about the RoutAura software project.\n\n"
        f"Question: {question}\n\n"
        f"{option_lines}\n\n"
        "Select the single best answer.\n"
        "Respond with exactly one letter: A, B, C, or D.\n"
    )


def build_dataset(
    records: list[dict[str, Any]],
    cache: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    rng = random.Random(SEED)
    output: list[dict[str, Any]] = []

    # 1) Keep all original training examples, preserving their metadata.
    for record in records:
        output.append(
            {
                **record,
                "kind": "original",
            }
        )

    # 2) Add 3 paraphrases per source record, preserving the original answer.
    for record in records:
        generated = cache[record["id"]]
        for paraphrase_index, paraphrase in enumerate(
            generated["paraphrases"], start=1
        ):
            output.append(
                {
                    **record,
                    "id": f"{record['id']}_p{paraphrase_index}",
                    "question": paraphrase.strip(),
                    "answer": record["answer"],  # unchanged source answer
                    "kind": "paraphrase",
                }
            )

    # 3) Only records with three distinct, non-answer distractors can be MCQ sources.
    eligible = []
    for record in records:
        generated = cache[record["id"]]
        distractors = [x.strip() for x in generated["distractors"]]
        normalized_distractors = [normalize(x) for x in distractors]
        normalized_answer = normalize(record["answer"])

        if len(set(normalized_distractors)) != 3:
            continue
        if any(not x for x in normalized_distractors):
            continue
        if any(x == normalized_answer for x in normalized_distractors):
            continue

        eligible.append((record, distractors))

    if len(eligible) < N_MCQ:
        raise RuntimeError(
            f"Only {len(eligible)} records have 3 valid distractors; "
            f"need {N_MCQ}. Do not silently create an unbalanced/smaller MCQ set. "
            "Review the cache and regenerate/fix invalid entries."
        )

    rng.shuffle(eligible)
    selected = eligible[:N_MCQ]

    # Assign letters AFTER filtering so final MCQ labels remain balanced.
    gold_letters = [LETTERS[i % 4] for i in range(N_MCQ)]
    rng.shuffle(gold_letters)

    for (record, distractors), gold in zip(selected, gold_letters):
        options_list = distractors.copy()
        options_list.insert(LETTERS.index(gold), record["answer"].strip())
        options = dict(zip(LETTERS, options_list))

        output.append(
            {
                **record,
                "id": f"{record['id']}_mcq",
                "question": build_mcq_question(record["question"], options), # type: ignore
                "answer": f"The correct answer is {gold}.",
                "kind": "mcq",
            }
        )

    rng.shuffle(output)
    return output


# ============================================================
# FINAL INTEGRITY CHECKS
# ============================================================

def check_final_dataset(
    dataset: list[dict[str, Any]],
    source_records: list[dict[str, Any]],
) -> None:
    counts = Counter(record.get("kind") for record in dataset)
    expected = {
        "original": EXPECTED_TRAIN_RECORDS,
        "paraphrase": EXPECTED_TRAIN_RECORDS * N_PARAPHRASES,
        "mcq": N_MCQ,
    }

    if dict(counts) != expected:
        raise AssertionError(f"Unexpected example counts: {dict(counts)}; expected {expected}")

    expected_total = sum(expected.values())
    if len(dataset) != expected_total:
        raise AssertionError(f"Expected {expected_total} examples, got {len(dataset)}")

    ids = [record["id"] for record in dataset]
    if len(ids) != len(set(ids)):
        raise AssertionError("Duplicate IDs found in final training dataset.")

    # Ensure originals and paraphrases preserve source answers exactly.
    source_by_id = {record["id"]: record for record in source_records}

    for record in dataset:
        kind = record["kind"]
        if kind == "original":
            source = source_by_id[record["id"]]
            if record["answer"] != source["answer"]:
                raise AssertionError(f"Original answer changed: {record['id']}")

        elif kind == "paraphrase":
            source_id = record["id"].rsplit("_p", 1)[0]
            source = source_by_id[source_id]
            if record["answer"] != source["answer"]:
                raise AssertionError(f"Paraphrase answer changed: {record['id']}")

    mcq_letters = Counter(
        record["answer"].rsplit(" ", 1)[-1].rstrip(".")
        for record in dataset
        if record["kind"] == "mcq"
    )
    if set(mcq_letters) != set(LETTERS):
        raise AssertionError(f"Missing MCQ answer positions: {dict(mcq_letters)}")
    if max(mcq_letters.values()) - min(mcq_letters.values()) > 1:
        raise AssertionError(f"MCQ answer letters are not balanced: {dict(mcq_letters)}")

    print("\nFINAL DATASET CHECKS PASSED")
    print(f"Total examples: {len(dataset)}")
    print(f"By type: {dict(counts)}")
    print(f"MCQ correct letters: {dict(mcq_letters)}")
    print("Original answers preserved: yes")
    print("Validation/test files accessed: no")


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Could not find {INPUT_FILE}. Confirm Google Drive is mounted "
            "and the raw 276-record train.json is at data/qa/train.json."
        )

    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GEMINI_API_KEY is not set. Add it to the environment or load it "
            "from Colab Secrets before running this script."
        )

    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Reading training split: {INPUT_FILE}")
    records = validate_source_records(load_json(INPUT_FILE))
    print(f"Verified {len(records)} raw training Q&A records.")

    client = genai.Client(api_key=api_key)

    print(f"\nGenerating/reusing cached data with {MODEL_NAMES}...")
    cache = generate_all(client, records)

    # Refuse to assemble if any training source lacks valid cached generation.
    for record in records:
        item = cache.get(record["id"])
        if not item:
            raise RuntimeError(f"Missing generated data for {record['id']}")
        result = {
            "paraphrases": item.get("paraphrases"),
            "distractors": item.get("distractors"),
        }
        valid, reason = validate_generation(result)
        if not valid:
            raise RuntimeError(f"Invalid cached data for {record['id']}: {reason}")

    print("\nAssembling mixed training dataset...")
    dataset = build_dataset(records, cache)
    check_final_dataset(dataset, records)

    save_json(OUTPUT_FILE, dataset)
    print(f"\nSaved: {OUTPUT_FILE}")

    print("\nReview these examples before tokenization:")
    for kind in ("paraphrase", "mcq"):
        example = next(item for item in dataset if item["kind"] == kind)
        print(f"\n--- {kind.upper()} EXAMPLE ---")
        print("Question:")
        print(example["question"])
        print("Answer:")
        print(example["answer"])


if __name__ == "__main__":
    main()
