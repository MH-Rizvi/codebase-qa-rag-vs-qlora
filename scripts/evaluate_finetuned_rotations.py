
import json
import re
from pathlib import Path
from collections import Counter

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel


# ============================================================
# CONFIGURATION
# ============================================================

BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
ADAPTER_PATH = Path("checkpoints/run_001/epoch_2")

DATA_DIR = Path("data")
ROTATIONS_DIR = DATA_DIR / "rotations"

USE_ADAPTER = False
RESULTS_DIR = Path("results/baseline/rotation_experiment")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

ROTATIONS = {
    "original": ROTATIONS_DIR / "original.json",
    "rotation_1": ROTATIONS_DIR / "rotation_1.json",
    "rotation_2": ROTATIONS_DIR / "rotation_2.json",
    "rotation_3": ROTATIONS_DIR / "rotation_3.json",
}

MAX_NEW_TOKENS = 4
RUN_NAME = "baseline_v3_rotations"


# ============================================================
# PROMPT AND ANSWER PARSING
# Keep identical to the original MCQ evaluation.
# ============================================================

def build_prompt(record):
    options = record["options"]

    prompt = (
        "<s>[INST] @RoutAura.\n"
        "You are answering a technical knowledge benchmark "
        "about the RoutAura software project.\n\n"
        f"Question: {record['question']}\n\n"
        f"A. {options['A']}\n"
        f"B. {options['B']}\n"
        f"C. {options['C']}\n"
        f"D. {options['D']}\n\n"
        "Select the single best answer.\n"
        "Respond with exactly one letter: A, B, C, or D.\n"
        "[/INST] The correct answer is"
    )

    return prompt


def extract_answer(response):
    match = re.match(r"^\W*([ABCD])\b", response)
    return match.group(1) if match else None


# ============================================================
# LOAD MODEL ONCE
# ============================================================

def load_model():
    print("\nLoading tokenizer...")

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

    print("Loading base model in 4-bit NF4...")

    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=quantization_config,
        torch_dtype=torch.float16,
        device_map="auto",
        low_cpu_mem_usage=True,
    )

    if USE_ADAPTER:
        print("Loading Epoch 2 LoRA adapter...")
        model = PeftModel.from_pretrained(
            base_model,
            ADAPTER_PATH,
            is_trainable=False
        )
    else:
        print("Using base model without LoRA adapter...")
        model = base_model

    model.eval()

    print("Model loaded successfully.")

    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH, is_trainable=False) if USE_ADAPTER else base_model  
    model.eval()

    print("Model and adapter loaded successfully.")

    return model, tokenizer


# ============================================================
# EVALUATE ONE ROTATION
# ============================================================

def evaluate_rotation(model, tokenizer, rotation_name, dataset_path):
    print("\n" + "=" * 65)
    print(f"EVALUATING: {rotation_name}")
    print("=" * 65)

    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    predictions = []

    correct = 0
    incorrect = 0
    invalid = 0

    letter_counts = Counter()

    for index, record in enumerate(dataset, start=1):

        prompt = build_prompt(record)

        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            add_special_tokens=False,
        )

        input_ids = inputs["input_ids"]

        # Verify the same BOS-token convention as the original evaluation.
        assert input_ids[0, 0].item() == tokenizer.bos_token_id
        assert (input_ids == tokenizer.bos_token_id).sum().item() == 1

        inputs = inputs.to("cuda")

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        # Decode only newly generated tokens.
        generated_tokens = outputs[0][input_ids.shape[1]:]

        raw_response = tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True,
        ).strip()

        predicted = extract_answer(raw_response)
        correct_answer = record["correct_answer"]

        is_correct = predicted == correct_answer

        if predicted is None:
            invalid += 1
        elif is_correct:
            correct += 1
        else:
            incorrect += 1

        if predicted is not None:
            letter_counts[predicted] += 1

        predictions.append({
            "id": record["id"],
            "predicted_answer": predicted,
            "correct_answer": correct_answer,
            "is_correct": is_correct,
            "raw_response": raw_response,
        })

        print(
            f"[{index:02d}/{len(dataset)}] "
            f"{record['id']} | "
            f"Predicted: {predicted} | "
            f"Correct: {correct_answer} | "
            f"{'CORRECT' if is_correct else 'INCORRECT'}"
        )

    total = len(dataset)
    accuracy = correct / total if total else 0

    summary = {
        "model": BASE_MODEL,
        "adapter": str(ADAPTER_PATH) if USE_ADAPTER else None,
        "run_name": RUN_NAME,
        "rotation": rotation_name,
        "total_questions": total,
        "correct": correct,
        "incorrect": incorrect,
        "invalid": invalid,
        "accuracy": accuracy,
        "accuracy_percent": round(accuracy * 100, 2),
        "predicted_letter_counts": {
            letter: letter_counts.get(letter, 0)
            for letter in ["A", "B", "C", "D"]
        },
    }

    # Save predictions separately for this rotation.
    predictions_path = RESULTS_DIR / (
        f"{RUN_NAME}_{rotation_name}_predictions.json"
    )

    with open(predictions_path, "w", encoding="utf-8") as f:
        json.dump(predictions, f, indent=2, ensure_ascii=False)

    # Save summary separately for this rotation.
    summary_path = RESULTS_DIR / (
        f"{RUN_NAME}_{rotation_name}_summary.json"
    )

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\nRotation summary:")
    print(f"Accuracy: {correct}/{total} ({accuracy * 100:.2f}%)")
    print(f"Incorrect: {incorrect}")
    print(f"Invalid: {invalid}")
    print(f"Letter counts: {dict(letter_counts)}")

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    # Check that all four input files exist before loading the model.
    for rotation_name, path in ROTATIONS.items():
        if not path.exists():
            raise FileNotFoundError(
                f"Missing rotation dataset: {path}"
            )

    if USE_ADAPTER and not ADAPTER_PATH.exists():
        raise FileNotFoundError(
            f"Missing adapter directory: {ADAPTER_PATH}"
    )

    model, tokenizer = load_model()

    all_summaries = []

    for rotation_name, dataset_path in ROTATIONS.items():
        summary = evaluate_rotation(
            model,
            tokenizer,
            rotation_name,
            dataset_path,
        )

        all_summaries.append(summary)

    # Aggregate results across the four rotations.
    total_questions = sum(
        item["total_questions"] for item in all_summaries
    )
    total_correct = sum(
        item["correct"] for item in all_summaries
    )
    total_incorrect = sum(
        item["incorrect"] for item in all_summaries
    )
    total_invalid = sum(
        item["invalid"] for item in all_summaries
    )

    aggregate = {
        "model": BASE_MODEL,
        "adapter": str(ADAPTER_PATH),
        "run_name": RUN_NAME,
        "experiment": "four_option_position_rotations",
        "rotations_evaluated": len(all_summaries),
        "questions_per_rotation": 60,
        "total_predictions": total_questions,
        "correct": total_correct,
        "incorrect": total_incorrect,
        "invalid": total_invalid,
        "aggregate_accuracy": (
            total_correct / total_questions
            if total_questions else 0
        ),
        "aggregate_accuracy_percent": round(
            total_correct / total_questions * 100, 2
        ) if total_questions else 0,
        "rotation_results": all_summaries,
    }

    aggregate_path = RESULTS_DIR / (
        f"{RUN_NAME}_rotation_aggregate_summary.json"
    )

    with open(aggregate_path, "w", encoding="utf-8") as f:
        json.dump(aggregate, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 65)
    print("ROTATION EXPERIMENT COMPLETED")
    print("=" * 65)

    for item in all_summaries:
        print(
            f"{item['rotation']:15s} "
            f"{item['correct']:2d}/{item['total_questions']} "
            f"({item['accuracy_percent']:.2f}%)"
        )

    print("-" * 65)
    print(
        f"Aggregate: {total_correct}/{total_questions} "
        f"({aggregate['aggregate_accuracy_percent']:.2f}%)"
    )
    print(f"\nResults saved in: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
