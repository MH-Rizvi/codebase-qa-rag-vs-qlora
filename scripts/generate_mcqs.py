
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

try:
    from google import genai
    from google.genai import types
except ImportError:
    print(
        "Missing dependency: google-genai\n"
        "Install it with: uv add google-genai",
        file=sys.stderr,
    )
    raise SystemExit(1)


# ---------------------------------------------------------
# PATHS AND CONFIGURATION
# ---------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_INPUT = (
    PROJECT_ROOT / "data" / "chunks" / "knowledge_chunks.json"
)
DEFAULT_OUTPUT = (
    PROJECT_ROOT / "data" / "mcq" / "mcq_test_raw.json"
)
DEFAULT_PROGRESS = (
    PROJECT_ROOT / "data" / "mcq" / "generation_progress.json"
)

DEFAULT_MODEL = "gemini-3.8-flash"

PART_TARGETS = {
    1: 10,
    2: 12,
    3: 12,
    4: 9,
    5: 9,
    6: 8,
}

OPTION_KEYS = {"A", "B", "C", "D"}


# ---------------------------------------------------------
# JSON UTILITIES
# ---------------------------------------------------------

def atomic_write_json(path: Path, data: Any) -> None:
    """Save JSON safely using a temporary file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2, ensure_ascii=False)
        file.write("\n")

    temporary_path.replace(path)


def load_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def extract_json_object(response_text: str) -> dict[str, Any]:
    """Parse JSON, tolerating surrounding Markdown fences."""
    text = response_text.strip()

    text = re.sub(
        r"^```(?:json)?\s*",
        "",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\s*```$", "", text)

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")

        if start < 0 or end <= start:
            raise ValueError(
                "Gemini response did not contain a JSON object."
            )

        parsed = json.loads(text[start:end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("Response must be a JSON object.")

    if not isinstance(parsed.get("mcqs"), list):
        raise ValueError("Response must contain an 'mcqs' list.")

    return parsed


# ---------------------------------------------------------
# PROMPT GENERATION
# ---------------------------------------------------------

def build_prompt(
    part_number: int,
    chunks: list[dict[str, Any]],
    target_count: int,
) -> str:

    source_material = []

    for chunk in chunks:
        source_material.append({
            "chunk_id": chunk.get("chunk_id"),
            "source_section": chunk.get("source_section"),
            "source_sections": chunk.get("source_sections", []),
            "heading_path": chunk.get("heading_path", []),
            "text": chunk.get("text", ""),
        })

    source_json = json.dumps(
        source_material,
        indent=2,
        ensure_ascii=False,
    )

    return f"""
You are creating an independent evaluation dataset for a
domain-specific language model about RoutAura.

The purpose is to evaluate whether a model understands the
RoutAura project knowledge base.

Use ONLY the supplied source material.
Do not use outside knowledge, assumptions, or invented details.

TASK
Generate exactly {target_count} high-quality multiple-choice
questions from Part {part_number} of the RoutAura knowledge base.

QUESTION REQUIREMENTS

1. Each question must have exactly four options: A, B, C, and D.
2. Exactly ONE option must be correct.
3. The other three options must be plausible but clearly incorrect
   according to the supplied source.
4. Avoid obviously silly or unrelated distractors.
5. Questions must be self-contained and understandable without
   seeing the source text.
6. Test meaningful understanding, not merely superficial wording.
7. Include a suitable mixture of factual, conceptual, technical,
   comparative, and scenario-based questions where supported.
8. Do not ask about information absent from the source.
9. Do not turn proposed future functionality into existing features.
10. Avoid duplicate or near-identical questions.
11. Do not reveal the correct answer in the question itself.
12. Do not make one question's answer dependent on another question.
13. Questions must be answerable using the supplied source material.
14. Avoid asking about the same fact repeatedly with slightly
    different wording.
15. Questions should test the domain knowledge rather than
    general programming knowledge.

SOURCE TRACEABILITY

Every question must include:
- source_chunk_id: the exact chunk ID that supports the question.
- source_section: the section containing the supporting information.

Choose one primary source chunk per question.
Do not invent chunk IDs or section numbers.

OUTPUT FORMAT

Return ONLY valid JSON in this exact structure:

{{
  "mcqs": [
    {{
      "question": "Question text",
      "options": {{
        "A": "First option",
        "B": "Second option",
        "C": "Third option",
        "D": "Fourth option"
      }},
      "correct_answer": "B",
      "explanation": "Brief explanation supported by the source.",
      "source_chunk_id": "CH_0001",
      "source_section": "1.1"
    }}
  ]
}}

The correct_answer field must contain only A, B, C, or D.

Do not include IDs. They will be assigned by the Python script.

Do not include Markdown fences, commentary, or additional keys.

SOURCE MATERIAL
--- BEGIN SOURCE ---
{source_json}
--- END SOURCE ---
""".strip()


# ---------------------------------------------------------
# VALIDATION
# ---------------------------------------------------------

def normalize_question(question: str) -> str:
    return re.sub(r"\s+", " ", question.strip().lower())


def validate_mcqs(
    raw_mcqs: list[Any],
    chunks: list[dict[str, Any]],
    target_count: int,
    existing_questions: set[str],
) -> list[dict[str, str]]:

    chunk_lookup = {
        chunk.get("chunk_id"): chunk
        for chunk in chunks
    }

    valid_mcqs = []
    batch_questions = set()

    if len(raw_mcqs) != target_count:
        raise ValueError(
            f"Expected {target_count} MCQs, "
            f"but Gemini returned {len(raw_mcqs)}."
        )

    for index, item in enumerate(raw_mcqs, start=1):

        if not isinstance(item, dict):
            raise ValueError(f"MCQ {index} is not an object.")

        question = item.get("question")
        options = item.get("options")
        correct_answer = item.get("correct_answer")
        explanation = item.get("explanation")
        chunk_id = item.get("source_chunk_id")
        source_section = item.get("source_section")

        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"MCQ {index} has an invalid question.")

        if not isinstance(options, dict):
            raise ValueError(f"MCQ {index} has invalid options.")

        if set(options.keys()) != OPTION_KEYS:
            raise ValueError(
                f"MCQ {index} must have exactly A, B, C, and D options."
            )

        for key, value in options.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(
                    f"MCQ {index} has an invalid option {key}."
                )

        if correct_answer not in OPTION_KEYS:
            raise ValueError(
                f"MCQ {index} has an invalid correct_answer."
            )

        if not isinstance(explanation, str) or not explanation.strip():
            raise ValueError(
                f"MCQ {index} has an invalid explanation."
            )

        if chunk_id not in chunk_lookup:
            raise ValueError(
                f"MCQ {index} references unknown chunk {chunk_id!r}."
            )

        source_chunk = chunk_lookup[chunk_id]

        if source_chunk.get("source_part") not in PART_TARGETS:
            raise ValueError(
                f"MCQ {index} references a chunk outside the expected parts."
            )

        if str(source_section) not in {
            str(section)
            for section in source_chunk.get("source_sections", [])
        } and str(source_section) != str(
            source_chunk.get("source_section")
        ):
            raise ValueError(
                f"MCQ {index} has a section that does not match "
                f"its source chunk."
            )

        normalized = normalize_question(question)

        if normalized in existing_questions or normalized in batch_questions:
            raise ValueError(
                f"Duplicate question detected in MCQ {index}."
            )

        batch_questions.add(normalized)

        valid_mcqs.append({
            "question": question.strip(),
            "options": {
                key: options[key].strip()
                for key in ("A", "B", "C", "D")
            },
            "correct_answer": correct_answer,
            "explanation": explanation.strip(),
            "source_chunk_id": chunk_id,
            "source_section": str(source_section),
        })

    return valid_mcqs


# ---------------------------------------------------------
# MODEL FALLBACK AND API GENERATION
# ---------------------------------------------------------

def is_quota_error(error: Exception) -> bool:
    """Identify errors where switching models may help."""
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


def generate_for_part(
    client: genai.Client,
    models: list[str],
    part_number: int,
    chunks: list[dict[str, Any]],
    target_count: int,
    existing_questions: set[str],
    retries: int,
) -> tuple[list[dict[str, str]], str]:

    prompt = build_prompt(
        part_number=part_number,
        chunks=chunks,
        target_count=target_count,
    )

    last_error = None

    for model_index, model in enumerate(models):

        print(f"  Trying model: {model}")

        for attempt in range(1, retries + 1):

            try:
                response = client.models.generate_content(
                    model=model,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                    ),
                )

                response_text = response.text

                if not response_text:
                    raise ValueError("Gemini returned an empty response.")

                parsed = extract_json_object(response_text)

                validated = validate_mcqs(
                    raw_mcqs=parsed["mcqs"],
                    chunks=chunks,
                    target_count=target_count,
                    existing_questions=existing_questions,
                )

                return validated, model

            except Exception as error:
                last_error = error

                print(
                    f"  Model {model}, attempt "
                    f"{attempt}/{retries} failed: {error}"
                )

                if is_quota_error(error):
                    print(
                        f"  Quota/rate-limit error. "
                        f"Switching away from {model}."
                    )
                    break

                if attempt < retries:
                    wait_seconds = min(2 ** (attempt - 1), 30)

                    print(
                        f"  Retrying in {wait_seconds} seconds..."
                    )

                    time.sleep(wait_seconds)

                else:
                    print(f"  Retries exhausted for {model}.")

        if model_index < len(models) - 1:
            print("  Moving to the next configured model.")

    raise RuntimeError(
        f"All configured models failed. Last error: {last_error}"
    )


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main() -> None:

    parser = argparse.ArgumentParser(
        description="Generate independent RoutAura MCQ evaluation data."
    )

    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--progress", type=Path, default=DEFAULT_PROGRESS)

    parser.add_argument(
        "--limit-parts",
        type=int,
        default=None,
        help="Maximum number of new parts to process in this run.",
    )

    parser.add_argument(
        "--retries",
        type=int,
        default=2,
        help="Maximum attempts per model for each part.",
    )

    args = parser.parse_args()

    if args.limit_parts is not None and args.limit_parts < 1:
        parser.error("--limit-parts must be at least 1.")

    if args.retries < 1:
        parser.error("--retries must be at least 1.")

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        print(
            "GEMINI_API_KEY was not found. Check your project-root .env.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    if not args.input.exists():
        print(f"Input file not found: {args.input}", file=sys.stderr)
        raise SystemExit(1)

    chunks = load_json(args.input, [])

    if not isinstance(chunks, list) or not chunks:
        raise ValueError("Input must contain a non-empty chunk list.")

    # Validate that all six expected parts exist.
    available_parts = {
        chunk.get("source_part")
        for chunk in chunks
    }

    missing_parts = set(PART_TARGETS) - available_parts

    if missing_parts:
        raise ValueError(
            f"Missing knowledge-base parts: {sorted(missing_parts)}"
        )

    output_records = load_json(args.output, [])

    progress = load_json(
        args.progress,
        {
            "processed_parts": [],
            "failed_parts": [],
        },
    )

    if not isinstance(output_records, list):
        raise ValueError("MCQ output must be a JSON list.")

    processed_parts = set(progress.get("processed_parts", []))

    # Recover completed parts from saved records if necessary.
    saved_counts = {}

    for record in output_records:
        if isinstance(record, dict):
            part = record.get("source_part")
            if part in PART_TARGETS:
                saved_counts[part] = saved_counts.get(part, 0) + 1

    for part, expected_count in PART_TARGETS.items():
        if saved_counts.get(part, 0) == expected_count:
            processed_parts.add(part)

    # Remove duplicate or invalid progress markers.
    processed_parts = {
        part for part in processed_parts
        if part in PART_TARGETS
    }

    # Check existing IDs and questions.
    existing_ids = [
        record.get("id")
        for record in output_records
        if isinstance(record, dict)
    ]

    if len(existing_ids) != len(set(existing_ids)):
        raise ValueError("Duplicate MCQ IDs found in existing output.")

    existing_questions = {
        normalize_question(record["question"])
        for record in output_records
        if isinstance(record, dict)
        and isinstance(record.get("question"), str)
    }

    # Build the model list from .env.
    primary_model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL)

    fallback_text = os.getenv("GEMINI_FALLBACK_MODELS", "")

    fallback_models = [
        model.strip()
        for model in fallback_text.split(",")
        if model.strip()
    ]

    models = list(dict.fromkeys([primary_model, *fallback_models]))

    pending_parts = [
        part
        for part in PART_TARGETS
        if part not in processed_parts
    ]

    if args.limit_parts is not None:
        pending_parts = pending_parts[:args.limit_parts]

    client = genai.Client(api_key=api_key)

    print("=" * 55)
    print("ROUTAURA MCQ GENERATION")
    print("=" * 55)
    print(f"Input chunks: {len(chunks)}")
    print(f"Primary model: {primary_model}")
    print(f"Fallback models: {fallback_models}")
    print(f"Models to try: {models}")
    print(f"Completed parts: {sorted(processed_parts)}")
    print(f"Parts remaining this run: {pending_parts}")
    print(f"Existing MCQs: {len(output_records)}")
    print(f"Output: {args.output}")
    print(f"Progress: {args.progress}")
    print("=" * 55)

    if not pending_parts:
        print("No new parts to process.")
        return

    for run_index, part_number in enumerate(pending_parts, start=1):

        part_chunks = [
            chunk
            for chunk in chunks
            if chunk.get("source_part") == part_number
        ]

        target_count = PART_TARGETS[part_number]

        print(
            f"\n[{run_index}/{len(pending_parts)}] "
            f"Processing Part {part_number}"
        )
        print(f"  Source chunks: {len(part_chunks)}")
        print(f"  Target MCQs: {target_count}")

        try:
            generated_mcqs, successful_model = generate_for_part(
                client=client,
                models=models,
                part_number=part_number,
                chunks=part_chunks,
                target_count=target_count,
                existing_questions=existing_questions,
                retries=args.retries,
            )

            next_id = len(output_records) + 1

            new_records = []

            for mcq in generated_mcqs:
                new_records.append({
                    "id": f"MCQ_{next_id:05d}",
                    **mcq,
                    "source_part": part_number,
                })

                next_id += 1

            output_records.extend(new_records)

            # Save the records before marking the part complete.
            atomic_write_json(args.output, output_records)

            for record in new_records:
                existing_questions.add(
                    normalize_question(record["question"])
                )

            processed_parts.add(part_number)

            progress["processed_parts"] = sorted(processed_parts)

            progress["failed_parts"] = [
                item
                for item in progress.get("failed_parts", [])
                if item.get("source_part") != part_number
            ]

            atomic_write_json(args.progress, progress)

            print(
                f"  Successfully generated {len(new_records)} MCQs."
            )
            print(f"  Model used: {successful_model}")
            print(f"  Total saved: {len(output_records)}")

        except Exception as error:
            print(
                f"  ERROR on Part {part_number}: {error}",
                file=sys.stderr,
            )

            failed_parts = [
                item
                for item in progress.get("failed_parts", [])
                if item.get("source_part") != part_number
            ]

            failed_parts.append({
                "source_part": part_number,
                "error": str(error),
            })

            progress["failed_parts"] = failed_parts
            atomic_write_json(args.progress, progress)

            print("  Part remains incomplete and can be retried later.")

    print("\n" + "=" * 55)
    print("MCQ GENERATION RUN FINISHED")
    print("=" * 55)
    print(f"Total MCQs saved: {len(output_records)}")
    print(f"Completed parts: {sorted(processed_parts)}")
    print(f"Remaining parts: {len(set(PART_TARGETS) - processed_parts)}")
    print(f"Recorded failures: {len(progress.get('failed_parts', []))}")
    print(f"Output: {args.output}")
    print(f"Progress: {args.progress}")


if __name__ == "__main__":
    main()
