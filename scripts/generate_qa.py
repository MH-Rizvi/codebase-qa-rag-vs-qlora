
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


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DEFAULT_INPUT = PROJECT_ROOT / "data" / "chunks" / "knowledge_chunks.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "data" / "qa" / "qa_pairs_raw.json"
DEFAULT_PROGRESS = PROJECT_ROOT / "data" / "qa" / "generation_progress.json"

DEFAULT_MODEL = "gemini-3.8-flash"

ALLOWED_CATEGORIES = {
    "architecture",
    "agent_orchestration",
    "tools_and_functionality",
    "retrieval_and_embeddings",
    "database",
    "frontend_and_user_experience",
    "deployment_and_infrastructure",
    "limitations_and_design_decisions",
}

ALLOWED_QUESTION_TYPES = {
    "factual",
    "conceptual",
    "technical",
    "comparative",
    "scenario_based",
    "limitation_aware",
}


def atomic_write_json(path: Path, data: Any) -> None:
    """Write JSON safely so an interrupted write does not corrupt the file."""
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


def build_prompt(chunk: dict[str, Any]) -> str:
    heading_path = " > ".join(chunk.get("heading_path", []))
    sections = ", ".join(chunk.get("source_sections", []))

    return f"""
You are creating a high-quality domain-specific training dataset about RoutAura.

Use ONLY the source text provided below. Do not use outside knowledge, assumptions,
or information that is not explicitly supported by the source.

SOURCE METADATA
- Chunk ID: {chunk.get("chunk_id")}
- Source part: {chunk.get("source_part")}
- Source section(s): {sections}
- Heading path: {heading_path}

TASK
Generate useful question-and-answer pairs that teach a language model the facts,
architecture, behavior, technical implementation, design decisions, and limitations
described in this source text.

QUALITY REQUIREMENTS
1. Every answer must be fully supported by the source text.
2. Do not invent implementation details, technologies, values, endpoints, behavior,
   capabilities, or explanations.
3. Preserve exact technical names and terminology from the source.
4. Make each question understandable on its own. Avoid phrases such as
   "according to this section" or "what does the above say?"
5. Questions should test different useful aspects of the source, not repeat the same
   fact with superficial wording changes.
6. Include a mix of relevant factual, conceptual, technical, comparative,
   scenario-based, and limitation-aware questions where the source supports them.
7. Answers should be direct and informative, normally 1–4 sentences. Use more detail
   only when the technical explanation requires it.
8. If the source does not provide enough information to answer a possible question,
   do not generate that question.
9. Do not turn unsupported possibilities or future plans into existing capabilities.
10. Do not generate multiple-choice questions. These records are for conversational
    Q&A training, not evaluation.
11. Generate as many pairs as the content warrants. For an information-dense chunk,
    around 3–6 may be appropriate; generate fewer for a short or narrow chunk.
    Quality and coverage matter more than reaching a quota.
12. Avoid questions whose answers depend on text in another chunk unless the provided
    source text itself contains enough context to answer them.

CATEGORIES
Choose exactly one category for each pair:
- architecture
- agent_orchestration
- tools_and_functionality
- retrieval_and_embeddings
- database
- frontend_and_user_experience
- deployment_and_infrastructure
- limitations_and_design_decisions

QUESTION TYPES
Choose exactly one:
- factual
- conceptual
- technical
- comparative
- scenario_based
- limitation_aware

OUTPUT FORMAT
Return only valid JSON, with this exact top-level structure:
{{
  "qa_pairs": [
    {{
      "question": "A self-contained question",
      "answer": "A source-supported answer",
      "category": "one_allowed_category",
      "question_type": "one_allowed_question_type"
    }}
  ]
}}

Do not include Markdown fences, commentary, source metadata, or any additional keys.

SOURCE TEXT
--- BEGIN SOURCE ---
{chunk.get("text", "")}
--- END SOURCE ---
""".strip()


def extract_json_object(response_text: str) -> dict[str, Any]:
    """Parse JSON, tolerating a surrounding Markdown code fence."""
    text = response_text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")

        if start < 0 or end <= start:
            raise ValueError("Gemini response did not contain a JSON object.")

        parsed = json.loads(text[start:end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("The JSON response must be an object.")

    if not isinstance(parsed.get("qa_pairs"), list):
        raise ValueError("The JSON response must contain a 'qa_pairs' list.")

    return parsed


def validate_pairs(raw_pairs: list[Any]) -> list[dict[str, str]]:
    """Validate and normalize generated fields."""
    valid_pairs = []

    for index, item in enumerate(raw_pairs, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Q&A item {index} is not a JSON object.")

        question = item.get("question")
        answer = item.get("answer")
        category = item.get("category")
        question_type = item.get("question_type")

        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"Q&A item {index} has an invalid question.")

        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"Q&A item {index} has an invalid answer.")

        if category not in ALLOWED_CATEGORIES:
            raise ValueError(f"Unsupported category: {category!r}")

        if question_type not in ALLOWED_QUESTION_TYPES:
            raise ValueError(f"Unsupported question_type: {question_type!r}")

        valid_pairs.append({
            "question": question.strip(),
            "answer": answer.strip(),
            "category": category,
            "question_type": question_type,
        })

    if not valid_pairs:
        raise ValueError("Gemini returned zero Q&A pairs for this chunk.")

    return valid_pairs


def generate_for_chunk(
    client: genai.Client,
    model: str,
    chunk: dict[str, Any],
    max_retries: int,
) -> list[dict[str, str]]:

    prompt = build_prompt(chunk)
    last_error = None

    for attempt in range(1, max_retries + 1):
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
            return validate_pairs(parsed["qa_pairs"])

        except Exception as error:
            last_error = error

            if attempt < max_retries:
                wait_seconds = min(2 ** (attempt - 1), 30)

                print(
                    f"  Attempt {attempt}/{max_retries} failed: {error}\n"
                    f"  Retrying in {wait_seconds} seconds..."
                )

                time.sleep(wait_seconds)

    raise RuntimeError(
        f"Generation failed after {max_retries} attempts: {last_error}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate RoutAura Q&A pairs from knowledge chunks."
    )

    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--progress", type=Path, default=DEFAULT_PROGRESS)

    parser.add_argument(
        "--start-chunk",
        type=int,
        default=1,
        help="First chunk position to process (1-based, inclusive).",
    )

    parser.add_argument(
        "--end-chunk",
        type=int,
        default=None,
        help="Last chunk position to process (1-based, inclusive).",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum number of NEW chunks to process in this run.",
    )

    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Maximum API attempts per chunk.",
    )

    args = parser.parse_args()

    if args.start_chunk < 1:
        parser.error("--start-chunk must be at least 1.")

    if args.end_chunk is not None and args.end_chunk < args.start_chunk:
        parser.error("--end-chunk cannot be smaller than --start-chunk.")

    if args.limit is not None and args.limit < 0:
        parser.error("--limit cannot be negative.")

    if args.retries < 1:
        parser.error("--retries must be at least 1.")

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        print(
            "GEMINI_API_KEY was not found. Check your project-root .env file.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    if not args.input.exists():
        print(f"Input file not found: {args.input}", file=sys.stderr)
        raise SystemExit(1)

    chunks = load_json(args.input, [])

    if not isinstance(chunks, list) or not chunks:
        print("Input JSON must contain a non-empty list of chunks.", file=sys.stderr)
        raise SystemExit(1)

    total_chunks = len(chunks)
    end_chunk = args.end_chunk if args.end_chunk is not None else total_chunks

    if args.start_chunk > total_chunks or end_chunk > total_chunks:
        parser.error(
            f"Chunk range must be between 1 and {total_chunks}."
        )

    qa_records = load_json(args.output, [])

    progress = load_json(
        args.progress,
        {"processed_chunk_ids": [], "failed_chunks": []},
    )

    if not isinstance(qa_records, list):
        raise ValueError("The existing Q&A output must be a JSON list.")

    # Recover completed chunks from both progress and saved Q&A records.
    processed_ids = set(progress.get("processed_chunk_ids", []))

    processed_ids.update(
        record.get("source_chunk_id")
        for record in qa_records
        if isinstance(record, dict) and record.get("source_chunk_id")
    )

    # Select only the assigned chunk range.
    selected_chunks = [
        chunk
        for position, chunk in enumerate(chunks, start=1)
        if args.start_chunk <= position <= end_chunk
    ]

    # Remove already completed chunks.
    pending_chunks = [
        chunk
        for chunk in selected_chunks
        if chunk.get("chunk_id") not in processed_ids
    ]

    # Optional batch limit, applied after range selection and resume filtering.
    if args.limit is not None:
        pending_chunks = pending_chunks[:args.limit]

    model = os.getenv("GEMINI_MODEL", DEFAULT_MODEL)
    client = genai.Client(api_key=api_key)

    print(f"Total input chunks: {total_chunks}")
    print(f"Assigned range: {args.start_chunk}-{end_chunk}")
    print(f"Already processed in this output: {len(processed_ids)}")
    print(f"New chunks to process: {len(pending_chunks)}")
    print(f"Model: {model}")
    print(f"Output: {args.output}")
    print(f"Progress: {args.progress}")
    print()

    if not pending_chunks:
        print("No new chunks to process. Existing progress is up to date.")
        return

    for position, chunk in enumerate(pending_chunks, start=1):
        chunk_id = chunk.get("chunk_id")

        print(
            f"[{position}/{len(pending_chunks)}] Processing "
            f"{chunk_id} ({chunk.get('word_count', '?')} words)..."
        )

        try:
            generated_pairs = generate_for_chunk(
                client=client,
                model=model,
                chunk=chunk,
                max_retries=args.retries,
            )

            next_id = len(qa_records) + 1
            new_records = []

            for pair in generated_pairs:
                new_records.append({
                    "id": f"QA_{next_id:05d}",
                    **pair,
                    "source_part": chunk.get("source_part"),
                    "source_section": chunk.get("source_section"),
                    "source_sections": chunk.get("source_sections", []),
                    "source_heading_path": chunk.get("heading_path", []),
                    "source_chunk_id": chunk_id,
                })

                next_id += 1

            qa_records.extend(new_records)

            # Save generated records before marking the chunk complete.
            atomic_write_json(args.output, qa_records)

            processed_ids.add(chunk_id)

            progress["processed_chunk_ids"] = sorted(processed_ids)

            progress["failed_chunks"] = [
                item
                for item in progress.get("failed_chunks", [])
                if item.get("chunk_id") != chunk_id
            ]

            atomic_write_json(args.progress, progress)

            print(
                f"  Saved {len(new_records)} Q&A pairs. "
                f"Total: {len(qa_records)}"
            )

        except Exception as error:
            print(f"  ERROR on {chunk_id}: {error}", file=sys.stderr)

            failed = progress.setdefault("failed_chunks", [])

            failed = [
                item for item in failed
                if item.get("chunk_id") != chunk_id
            ]

            failed.append({
                "chunk_id": chunk_id,
                "error": str(error),
            })

            progress["failed_chunks"] = failed
            atomic_write_json(args.progress, progress)

            print("  Chunk remains incomplete and can be retried later.")

    print("\nGeneration run finished.")
    print(f"Total Q&A pairs saved: {len(qa_records)}")
    print(f"Chunks processed in this output: {len(processed_ids)}")
    print(f"Chunks with recorded errors: {len(progress.get('failed_chunks', []))}")
    print(f"Q&A file: {args.output}")
    print(f"Progress file: {args.progress}")


if __name__ == "__main__":
    main()
