
import json
from pathlib import Path

# Input files
MY_FILE = Path("data/qa/qa_pairs_raw.json")
HAMNAH_FILE = Path("data/qa/qa_pairs_hamnah.json")

# Output file
OUTPUT_FILE = Path("data/qa/qa_pairs_merged.json")


def load_qa_pairs(file_path):
    with file_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"{file_path} must contain a JSON array.")

    return data


def main():
    my_pairs = load_qa_pairs(MY_FILE)
    hamnah_pairs = load_qa_pairs(HAMNAH_FILE)

    # Preserve your existing IDs and assign new IDs to Hamnah's records.
    merged_pairs = []

    for i, pair in enumerate(my_pairs, start=1):
        pair = pair.copy()
        pair["id"] = f"QA_{i:05d}"
        merged_pairs.append(pair)

    next_id = len(merged_pairs) + 1

    for i, pair in enumerate(hamnah_pairs, start=next_id):
        pair = pair.copy()
        pair["id"] = f"QA_{i:05d}"
        merged_pairs.append(pair)

    # Save merged dataset
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        json.dump(merged_pairs, f, indent=4, ensure_ascii=False)

    # Summary
    print("Merge completed successfully.")
    print(f"Your Q&A pairs:       {len(my_pairs)}")
    print(f"Hamnah's Q&A pairs:   {len(hamnah_pairs)}")
    print(f"Total Q&A pairs:      {len(merged_pairs)}")
    print(f"First ID:             {merged_pairs[0]['id']}")
    print(f"Last ID:              {merged_pairs[-1]['id']}")
    print(f"Output:               {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
