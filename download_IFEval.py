from datasets import load_dataset
import json
from pathlib import Path

OUTPUT_DIR = Path("data")
OUTPUT_DIR.mkdir(exist_ok=True)

print("Downloading IFEval...")

dataset = load_dataset("google/IFEval")

print(dataset)

with open("data/ifeval.jsonl", "w", encoding="utf-8") as f:
    for sample in dataset["train"]:
        f.write(json.dumps(sample, ensure_ascii=False) + "\n")

print("Done!")
