import json
from pathlib import Path


ORIGINAL_DATA = Path("data/ifeval.jsonl")
SELECTED_FILE = Path("results/mbr_selected_summary.jsonl")

EVAL_INPUT_DIR = Path("eval_inputs")
EVAL_OUTPUT_DIR = Path("eval_outputs")

EVAL_INPUT_DIR.mkdir(exist_ok=True)
EVAL_OUTPUT_DIR.mkdir(exist_ok=True)


def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    selected_rows = load_jsonl(SELECTED_FILE)

    prompts = {row["prompt"] for row in selected_rows}

    # 只导出你实际跑过的 prompt，不然官方 IFEval 会找不到 response
    original_rows = load_jsonl(ORIGINAL_DATA)
    matched_inputs = [row for row in original_rows if row["prompt"] in prompts]

    input_path = EVAL_INPUT_DIR / "ifeval_selected.jsonl"
    with input_path.open("w", encoding="utf-8") as f:
        for row in matched_inputs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    files = {}

    for row in selected_rows:
        method = row["method"]
        if method not in files:
            files[method] = (EVAL_OUTPUT_DIR / f"{method}.jsonl").open("w", encoding="utf-8")

        item = {
            "prompt": row["prompt"],
            "response": row["selected_response"],
        }

        files[method].write(json.dumps(item, ensure_ascii=False) + "\n")

    for f in files.values():
        f.close()

    print("Saved input:", input_path)
    print("Saved outputs:", EVAL_OUTPUT_DIR)


if __name__ == "__main__":
    main()
