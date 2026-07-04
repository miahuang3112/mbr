import json
from pathlib import Path
from openai import OpenAI
from tqdm import tqdm


# ==========================
# Config
# ==========================

MODEL = "Qwen/Qwen3.5-0.8B"
BASE_URL = "http://127.0.0.1:8000/v1"

INPUT_FILE = Path("data/ifeval.jsonl")
OUTPUT_FILE = Path("outputs/candidates.jsonl")

N_CANDIDATES = 5
MAX_SAMPLES = None  
TEMPERATURE = 1.0
TOP_P = 0.95
MAX_TOKENS = 8192


client = OpenAI(
    api_key="EMPTY",
    base_url=BASE_URL,
)


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_content_and_thinking(message):
    content = message.content or ""

    thinking = (
        getattr(message, "reasoning_content", None)
        or getattr(message, "reasoning", None)
        or ""
    )

    if not thinking and hasattr(message, "model_extra") and message.model_extra:
        thinking = (
            message.model_extra.get("reasoning_content")
            or message.model_extra.get("reasoning")
            or ""
        )

    if not thinking and "<think>" in content and "</think>" in content:
        thinking = content.split("<think>", 1)[1].split("</think>", 1)[0].strip()
        content = content.split("</think>", 1)[1].strip()

    return content.strip(), thinking.strip()


def generate_one(prompt):
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "user", "content": prompt}
        ],
        max_tokens=MAX_TOKENS,
        temperature=TEMPERATURE,
        top_p=TOP_P,
        presence_penalty=1.5,
        extra_body={
            "top_k": 20,
            "chat_template_kwargs": {"enable_thinking": True},
            },
      )

    message = response.choices[0].message
    content, thinking = extract_content_and_thinking(message)

    return {
        "response": content,
        "thinking": thinking,
    }


def main():
    OUTPUT_FILE.parent.mkdir(exist_ok=True)

    data = load_jsonl(INPUT_FILE)

    if MAX_SAMPLES is not None:
        data = data[:MAX_SAMPLES]

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        for item in tqdm(data):
            prompt_id = item.get("id", item.get("key"))
            prompt = item["prompt"]

            candidates = []

            for _ in range(N_CANDIDATES):
                candidate = generate_one(prompt)
                candidates.append(candidate)

            result = {
                "id": prompt_id,
                "prompt": prompt,
                "candidates": candidates,
            }

            f.write(json.dumps(result, ensure_ascii=False) + "\n")

    print(f"Done! Saved to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
