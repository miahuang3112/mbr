import json
import re
import time
import numpy as np
from pathlib import Path
from openai import OpenAI
from transformers import AutoTokenizer


INPUT_FILE = Path("outputs/candidates.jsonl")
OUTPUT_DIR = Path("outputs")

JUDGE_MODEL = "prometheus-eval/prometheus-7b-v2.0"
BASE_URL = "http://127.0.0.1:8000/v1"

# If Prometheus is served with --max-model-len 8192, use 7000.
# If Prometheus is served with --max-model-len 4096, change this to 3500.
MAX_INPUT_TOKENS = 7000
MAX_OUTPUT_TOKENS = 256

client = OpenAI(
    api_key="EMPTY",
    base_url=BASE_URL,
)

tokenizer = AutoTokenizer.from_pretrained(
    JUDGE_MODEL,
    trust_remote_code=True,
)


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(results, path):
    with path.open("w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def count_tokens(text):
    return len(tokenizer.encode(text or "", add_special_tokens=False))


def truncate_middle_by_tokens(text, max_tokens):
    text = text or ""
    tokens = tokenizer.encode(text, add_special_tokens=False)

    if len(tokens) <= max_tokens:
        return text

    half = max_tokens // 2
    first = tokenizer.decode(tokens[:half], skip_special_tokens=True)
    last = tokenizer.decode(tokens[-half:], skip_special_tokens=True)

    return first + "\n...[truncated middle]...\n" + last

def extract_score(text):
    text = text or ""

    patterns = [
        r"\[RESULT\]\s*[:：]?\s*([1-5])",
        r"Final score\s*[:：]?\s*([1-5])",
        r"(?:the\s+)?overall\s+score\s+is\s*([1-5])",
        r"(?:the\s+)?score\s+is\s*([1-5])",
        r"Overall score\s*[:：]?\s*([1-5])",
        r"Score\s*[:：]?\s*([1-5])",
        r"\b([1-5])\s*/\s*5\b",
        r"rating\s*[:：]?\s*([1-5])",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            return int(match.group(1))

    lower = text.lower()

    # Fallback from Prometheus feedback text.
    if any(x in lower for x in ["unrelated", "contradictory", "does not align", "fails to"]):
        return 1
    if any(x in lower for x in ["weak overlap", "major missing", "substantial mismatch"]):
        return 2
    if any(x in lower for x in ["partial overlap", "some overlap", "captures some"]):
        return 3
    if any(x in lower for x in ["mostly", "minor missing", "minor differences"]):
        return 4
    if any(x in lower for x in ["same core meaning", "fully matches", "almost the same"]):
        return 5

    print("Could not parse score from:")
    print(text[:800])
    return 3


def build_utility_prompt(task_prompt, candidate, reference, target_field):
    task_prompt = truncate_middle_by_tokens(task_prompt, 800)

    if target_field == "thinking":
        candidate = truncate_middle_by_tokens(candidate, 2500)
        reference = truncate_middle_by_tokens(reference, 2500)
        object_name = "reasoning"
    else:
        candidate = truncate_middle_by_tokens(candidate, 2000)
        reference = truncate_middle_by_tokens(reference, 2000)
        object_name = "answer"

    judge_prompt = f"""
You are judging consensus between model outputs for Minimum Bayes Risk decoding.

Task prompt:
{task_prompt}

Candidate {object_name}:
{candidate}

Reference {object_name}:
{reference}

Your job:
Judge how well the candidate matches the reference in core meaning.

Important rules:
- Do not decide which one is generally better.
- Do not judge writing style.
- Treat the reference as the standard.
- The score is directional: candidate compared to reference may be different from reference compared to candidate.
- If the candidate covers the core meaning of the reference, give a high score.
- If the candidate misses important information from the reference, give a lower score.
- If they contradict each other, give a low score.

Score:
5 = Same core meaning; candidate fully matches the reference.
4 = Mostly same meaning; only minor missing details.
3 = Partial overlap; candidate captures some but not all key points.
2 = Weak overlap; major missing points or substantial mismatch.
1 = Unrelated or contradictory.

You must end your answer with exactly one final line:
[RESULT] X

where X is one integer from 1 to 5.
"""

    if count_tokens(judge_prompt) <= MAX_INPUT_TOKENS:
        return judge_prompt

    if target_field == "thinking":
        candidate = truncate_middle_by_tokens(candidate, 1800)
        reference = truncate_middle_by_tokens(reference, 1800)
    else:
        candidate = truncate_middle_by_tokens(candidate, 1500)
        reference = truncate_middle_by_tokens(reference, 1500)

    return f"""
You are judging consensus between model outputs for Minimum Bayes Risk decoding.

Task prompt:
{task_prompt}

Candidate {object_name}:
{candidate}

Reference {object_name}:
{reference}

Score:
5 = Same core meaning.
4 = Mostly same meaning.
3 = Partial overlap.
2 = Weak overlap.
1 = Unrelated or contradictory.

Do not provide extra explanation.
Output only:
[RESULT] X
"""


def judge_pair(task_prompt, candidate, reference, target_field):
    judge_prompt = build_utility_prompt(
        task_prompt=task_prompt,
        candidate=candidate,
        reference=reference,
        target_field=target_field,
    )

    response = client.chat.completions.create(
        model=JUDGE_MODEL,
        messages=[
            {"role": "user", "content": judge_prompt}
        ],
        temperature=0,
        max_tokens=MAX_OUTPUT_TOKENS,
    )

    raw_text = response.choices[0].message.content.strip()
    score = extract_score(raw_text)

    return score, raw_text


def run_utility_mbr(data, target_field):
    results = []

    for item in data:
        prompt_id = item.get("id", item.get("key"))
        task_prompt = item.get("prompt", "")
        candidates = item["candidates"]
        n = len(candidates)

        print(f"Scoring {prompt_id} on {target_field}...")

        matrix = [[0.0 for _ in range(n)] for _ in range(n)]
        raw_judgements = [[None for _ in range(n)] for _ in range(n)]

        for i in range(n):
            candidate_text = candidates[i].get(target_field, "").strip()

            for j in range(n):
                if i == j:
                    continue

                reference_text = candidates[j].get(target_field, "").strip()

                if not candidate_text or not reference_text:
                    score = 0
                    raw_text = "Empty candidate or reference."
                else:
                    score, raw_text = judge_pair(
                        task_prompt=task_prompt,
                        candidate=candidate_text,
                        reference=reference_text,
                        target_field=target_field,
                    )

                matrix[i][j] = score
                raw_judgements[i][j] = raw_text

                time.sleep(0.1)

        scores = []

        for i in range(n):
            valid_scores = [
                matrix[i][j]
                for j in range(n)
                if i != j
            ]
            scores.append(float(np.mean(valid_scores)) if valid_scores else 0.0)

        best_idx = int(np.argmax(scores))

        results.append({
            "id": prompt_id,
            "prompt": task_prompt,
            "target_field": target_field,
            "scores": scores,
            "utility_matrix": matrix,
            "raw_judgements": raw_judgements,
            "selected_index": best_idx,
            "selected_candidate": candidates[best_idx],
            "selected_response": candidates[best_idx].get("response", ""),
            "selected_thinking": candidates[best_idx].get("thinking", ""),
        })

    return results


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)

    data = load_jsonl(INPUT_FILE)

    print("Running utility MBR on response...")
    response_results = run_utility_mbr(data, "response")
    save_jsonl(response_results, OUTPUT_DIR / "mbr_utility_response.jsonl")

    print("Running utility MBR on thinking...")
    thinking_results = run_utility_mbr(data, "thinking")
    save_jsonl(thinking_results, OUTPUT_DIR / "mbr_utility_thinking.jsonl")

    print("Done!")


if __name__ == "__main__":
    main()
