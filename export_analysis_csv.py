import json
import csv
from pathlib import Path

METHOD_FILES = {
    "similarity_response": "outputs/mbr_similarity_response.jsonl",
    "similarity_thinking": "outputs/mbr_similarity_thinking.jsonl",
    "similarity_combined": "outputs/mbr_similarity_combined.jsonl",
    "utility_response": "outputs/mbr_utility_response.jsonl",
    "utility_thinking": "outputs/mbr_utility_thinking.jsonl",
    "utility_combined": "outputs/mbr_utility_combined.jsonl",
}

OUT_DIR = Path("results")
OUT_DIR.mkdir(exist_ok=True)


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


summary_rows = []
detail_rows = []

for method, path in METHOD_FILES.items():
    data = load_jsonl(path)

    for item in data:
        prompt_id = item["id"]
        prompt = item.get("prompt", "")
        scores = item["scores"]
        selected_index = item["selected_index"]

        selected_candidate = item.get("selected_candidate", {})
        selected_response = item.get("selected_response", selected_candidate.get("response", ""))
        selected_thinking = item.get("selected_thinking", selected_candidate.get("thinking", ""))

        summary_rows.append({
            "id": prompt_id,
            "method": method,
            "selected_index": selected_index,
            "selected_score": scores[selected_index],
            "all_scores": json.dumps(scores, ensure_ascii=False),
            "prompt": prompt,
            "selected_response": selected_response,
            "selected_thinking": selected_thinking,
        })

        candidates = item.get("candidates") or []
        if not candidates and "selected_candidate" in item:
            # fallback: candidates are sometimes not stored in combined file
            candidates = []

        for i, score in enumerate(scores):
            row = {
                "id": prompt_id,
                "method": method,
                "candidate_index": i,
                "score": score,
                "is_selected": i == selected_index,
                "prompt": prompt,
            }

            if candidates and i < len(candidates):
                row["candidate_response"] = candidates[i].get("response", "")
                row["candidate_thinking"] = candidates[i].get("thinking", "")
                row["decoding_type"] = candidates[i].get("decoding_type", "")
                row["temperature"] = candidates[i].get("temperature", "")
            else:
                row["candidate_response"] = ""
                row["candidate_thinking"] = ""
                row["decoding_type"] = ""
                row["temperature"] = ""

            detail_rows.append(row)


with open(OUT_DIR / "mbr_summary_6configs.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=summary_rows[0].keys())
    writer.writeheader()
    writer.writerows(summary_rows)

with open(OUT_DIR / "mbr_detail_6configs.csv", "w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=detail_rows[0].keys())
    writer.writeheader()
    writer.writerows(detail_rows)

print("Saved summary -> results/mbr_summary_6configs.csv")
print("Saved detail  -> results/mbr_detail_6configs.csv")
