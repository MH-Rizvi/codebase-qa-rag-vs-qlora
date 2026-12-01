
import json
from pathlib import Path

from transformers import AutoTokenizer

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_NAME = "mistralai/Mistral-7B-Instruct-v0.2"
MAX_LENGTH = 224

INPUT_FILES = {
    "train": PROJECT_ROOT / "data/processed/train_v2.json",
    "validation": PROJECT_ROOT / "data/processed/validation.json",
}

OUTPUT_FILES = {
    "train": PROJECT_ROOT / "data/processed/tokenized_train_v2.json",
    "validation": PROJECT_ROOT / "data/processed/tokenized_validation.json",
}


# --------------------------------------------------
# LOAD TOKENIZER
# --------------------------------------------------

print("Loading Mistral tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME,
    use_fast=True
)

if not tokenizer.is_fast:
    raise RuntimeError("A fast tokenizer is required for offset mapping.")

BOS_ID = tokenizer.bos_token_id
EOS_ID = tokenizer.eos_token_id

print(f"BOS token ID: {BOS_ID}")
print(f"EOS token ID: {EOS_ID}")
print(f"Maximum sequence length: {MAX_LENGTH}")


# --------------------------------------------------
# TOKENIZE ONE EXAMPLE
# --------------------------------------------------

def tokenize_record(record):

    text = record["text"]

    # Find the end of the instruction/question.
    marker = "[/INST]"

    if marker not in text:
        raise ValueError(
            f"Missing instruction boundary in {record['id']}"
        )

    answer_start = text.index(marker) + len(marker)

    # Skip whitespace between the instruction and answer.
    while answer_start < len(text) and text[answer_start].isspace():
        answer_start += 1

    # Tokenize the complete example.
    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=True,
        max_length=MAX_LENGTH,
        padding=False,
        return_offsets_mapping=True
    )

    input_ids = encoded["input_ids"]
    attention_mask = encoded["attention_mask"]
    offsets = encoded["offset_mapping"]

    # Verify special tokens.
    if input_ids.count(BOS_ID) != 1:
        raise ValueError(
            f"Expected exactly one BOS token in {record['id']}"
        )

    if input_ids.count(EOS_ID) != 1:
        raise ValueError(
            f"Expected exactly one EOS token in {record['id']}"
        )

    # Create answer-only labels.
    labels = []

    for token_id, (start, end) in zip(input_ids, offsets):

        # Always preserve EOS as a training target.
        if token_id == EOS_ID:
            labels.append(token_id)

        # Ignore prompt and question tokens.
        elif end <= answer_start:
            labels.append(-100)

        # Learn from answer tokens.
        else:
            labels.append(token_id)

    # Ensure the answer and EOS were not completely masked.
    if all(label == -100 for label in labels):
        raise ValueError(
            f"No answer tokens found in {record['id']}"
        )

    if labels[-1] != EOS_ID:
        raise ValueError(
            f"EOS is not the final training target in {record['id']}"
        )

    # Preserve original metadata and add tokenization fields.
    result = {
        "id": record["id"],
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "token_count": len(input_ids)
    }

    return result


# --------------------------------------------------
# PROCESS DATASET
# --------------------------------------------------

def process_dataset(name, input_path, output_path):

    print(f"\nProcessing {name} dataset...")

    with open(input_path, "r", encoding="utf-8") as f:
        records = json.load(f)

    tokenized_records = []
    errors = []

    for record in records:
        try:
            tokenized_records.append(
                tokenize_record(record)
            )

        except Exception as error:
            errors.append({
                "id": record.get("id", "UNKNOWN"),
                "error": str(error)
            })

    if errors:
        print(f"Errors found: {len(errors)}")
        for error in errors:
            print(error)

        raise RuntimeError(
            f"{name} dataset contains tokenization errors."
        )

    # Save tokenized records.
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(
            tokenized_records,
            f,
            indent=2,
            ensure_ascii=False
        )

    lengths = [
        record["token_count"]
        for record in tokenized_records
    ]

    print(f"Original records: {len(records)}")
    print(f"Successfully tokenized: {len(tokenized_records)}")
    print(f"Minimum tokens: {min(lengths)}")
    print(f"Maximum tokens: {max(lengths)}")
    print(f"Average tokens: {sum(lengths) / len(lengths):.2f}")
    print(f"Output: {output_path.relative_to(PROJECT_ROOT)}")

    return tokenized_records


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 60)
    print("MISTRAL DATASET TOKENIZATION - RUN 002")
    print("=" * 60)

    train_records = process_dataset(
        "Training",
        INPUT_FILES["train"],
        OUTPUT_FILES["train"]
    )

    print("\n" + "=" * 60)
    print("TOKENIZATION COMPLETED SUCCESSFULLY")
    print("=" * 60)

    print(f"Training records: {len(train_records)}")
    print(f"Output: {OUTPUT_FILES['train'].relative_to(PROJECT_ROOT)}")

    sample = train_records[0]

    print("\nSAMPLE TOKENIZED RECORD")
    print(f"ID: {sample['id']}")
    print(f"Token count: {sample['token_count']}")

    print("\nDecoded complete example:")
    print(tokenizer.decode(
        sample["input_ids"],
        skip_special_tokens=False
    ))

    print("\nDecoded answer-only targets:")
    answer_ids = [
        token_id
        for token_id, label in zip(
            sample["input_ids"],
            sample["labels"]
        )
        if label != -100
    ]

    print(tokenizer.decode(
        answer_ids,
        skip_special_tokens=False
    ))

    print("\nRESULT: TRAINING TOKENIZATION CHECKS PASSED")


if __name__ == "__main__":
    main()