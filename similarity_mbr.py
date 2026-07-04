import json
import numpy as np
from pathlib import Path
from sentence_transformers import SentenceTransformer


INPUT_FILE = Path("outputs/candidates.jsonl")
OUTPUT_DIR = Path("outputs")

EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(data, path):
    with path.open("w", encoding="utf-8") as f:
        for item in data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def cosine_similarity_matrix(embeddings):
    embeddings = np.asarray(embeddings)
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    embeddings = embeddings / np.clip(norms, 1e-8, None)
    return embeddings @ embeddings.T


def get_embeddings(model, texts):
    texts = [text if text.strip() else " " for text in texts]

    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )

    return embeddings


def run_similarity_mbr(data, target_field, model):
    results = []

    for item in data:
        prompt_id = item.get("id", item.get("key"))
        prompt = item.get("prompt", "")
        candidates = item["candidates"]

        texts = [
            candidate.get(target_field, "").strip()
            for candidate in candidates
        ]

        embeddings = get_embeddings(model, texts)
        matrix = cosine_similarity_matrix(embeddings)

        n = len(candidates)
        scores = []

        for i in range(n):
            other_scores = [
                float(matrix[i][j])
                for j in range(n)
                if i != j
            ]

            if other_scores:
                scores.append(sum(other_scores) / len(other_scores))
            else:
                scores.append(0.0)

        best_idx = max(range(n), key=lambda i: scores[i])

        results.append({
            "id": prompt_id,
            "prompt": prompt,
            "target_field": target_field,
            "scores": scores,
            "similarity_matrix": matrix.tolist(),
            "selected_index": best_idx,
            "selected_candidate": candidates[best_idx],
            "selected_response": candidates[best_idx].get("response", ""),
            "selected_thinking": candidates[best_idx].get("thinking", ""),
        })

    return results


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    data = load_jsonl(INPUT_FILE)

    print("Loading embedding model with sentence-transformers...")
    model = SentenceTransformer(EMBED_MODEL)

    print("Running similarity MBR on response...")
    response_results = run_similarity_mbr(data, "response", model)
    save_jsonl(response_results, OUTPUT_DIR / "mbr_similarity_response.jsonl")

    print("Running similarity MBR on thinking...")
    thinking_results = run_similarity_mbr(data, "thinking", model)
    save_jsonl(thinking_results, OUTPUT_DIR / "mbr_similarity_thinking.jsonl")

    print("Done!")


if __name__ == "__main__":
    main()
