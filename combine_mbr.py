import json
from pathlib import Path
import numpy as np

CANDIDATES_FILE = Path("outputs/candidates.jsonl")
OUTPUT_DIR = Path("outputs")

WEIGHT_RESPONSE = 0.5
WEIGHT_THINKING = 0.5


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(data, path):
    with path.open("w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def load_candidates_by_id():
    data = load_jsonl(CANDIDATES_FILE)
    return {str(item["id"]): item for item in data}


def combine_method(method_name):
    response_path = OUTPUT_DIR / f"mbr_{method_name}_response.jsonl"
    thinking_path = OUTPUT_DIR / f"mbr_{method_name}_thinking.jsonl"

    response_results = load_jsonl(response_path)
    thinking_results = load_jsonl(thinking_path)

    candidates_by_id = load_candidates_by_id()

    thinking_by_id = {
        str(item["id"]): item
        for item in thinking_results
    }

    combined_results = []

    for response_item in response_results:
        prompt_id = str(response_item["id"])
        thinking_item = thinking_by_id[prompt_id]

        response_scores = np.array(response_item["scores"], dtype=float)
        thinking_scores = np.array(thinking_item["scores"], dtype=float)

        combined_scores = (
            WEIGHT_RESPONSE * response_scores
            + WEIGHT_THINKING * thinking_scores
        )

        best_idx = int(np.argmax(combined_scores))

        original_item = candidates_by_id[prompt_id]
        candidates = original_item["candidates"]

        combined_results.append({
            "id": original_item["id"],
            "prompt": original_item["prompt"],
            "method": f"{method_name}_combined",
            "weights": {
                "response": WEIGHT_RESPONSE,
                "thinking": WEIGHT_THINKING,
            },
            "response_scores": response_scores.tolist(),
            "thinking_scores": thinking_scores.tolist(),
            "scores": combined_scores.tolist(),
            "selected_index": best_idx,
            "selected_candidate": candidates[best_idx],
            "selected_response": candidates[best_idx].get("response", ""),
            "selected_thinking": candidates[best_idx].get("thinking", ""),
        })

    output_path = OUTPUT_DIR / f"mbr_{method_name}_combined.jsonl"
    save_jsonl(combined_results, output_path)

    print(f"Saved -> {output_path}")


def main():
    combine_method("similarity")
    combine_method("utility")


if __name__ == "__main__":
    main()
