import json
import csv
from pathlib import Path


RESULT_FILES = {
    "similarity_response": Path("outputs/mbr_similarity_response.jsonl"),
    "similarity_thinking": Path("outputs/mbr_similarity_thinking.jsonl"),
    "similarity_combined": Path("outputs/mbr_similarity_combined.jsonl"),

    "utility_response": Path("outputs/mbr_utility_response.jsonl"),
    "utility_thinking": Path("outputs/mbr_utility_thinking.jsonl"),
    "utility_combined": Path("outputs/mbr_utility_combined.jsonl"),
}

OUTPUT_DIR = Path("results")
OUTPUT_JSONL = OUTPUT_DIR / "mbr_selected_summary.jsonl"
OUTPUT_CSV = OUTPUT_DIR / "mbr_selected_summary.csv"


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    all_rows = []

    for method_name, path in RESULT_FILES.items():
        if not path.exists():
            print(f"Skip missing file: {path}")
            continue

        data = load_jsonl(path)

        for item in data:
            scores = item.get("scores", [])
            selected_index = item.get("selected_index")

            if selected_index is None and scores:
                selected_index = max(range(len(scores)), key=lambda i: scores[i])

            selected_candidate = item.get("selected_candidate", {})

            row = {
                "id": item.get("id"),
                "method": method_name,
                "target_field": item.get("target_field"),
                "selected_index": selected_index,
                "selected_score": scores[selected_index] if scores else None,
                "scores": scores,
                "prompt": item.get("prompt", ""),
                "selected_response": selected_candidate.get("response", item.get("selected_response", "")),
                "selected_thinking": selected_candidate.get("thinking", item.get("selected_thinking", "")),
            }

            all_rows.append(row)

    with OUTPUT_JSONL.open("w", encoding="utf-8") as f:
        for row in all_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    with OUTPUT_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "id",
                "method",
                "target_field",
                "selected_index",
                "selected_score",
                "prompt",
                "selected_response",
                "selected_thinking",
            ],
        )
        writer.writeheader()

        for row in all_rows:
            writer.writerow({
                "id": row["id"],
                "method": row["method"],
                "target_field": row["target_field"],
                "selected_index": row["selected_index"],
                "selected_score": row["selected_score"],
                "prompt": row["prompt"],
                "selected_response": row["selected_response"],
                "selected_thinking": row["selected_thinking"],
            })

    print(f"Saved JSONL -> {OUTPUT_JSONL}")
    print(f"Saved CSV -> {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
