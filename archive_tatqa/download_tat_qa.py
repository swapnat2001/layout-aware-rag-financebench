import json
from datasets import load_dataset

# Load TAT-QA from Hugging Face (or local tatqa_dataset_dev.json if downloaded)
ds = load_dataset("next-tat/TAT-QA", split="validation")
sample = ds[0]

print("=== TAT-QA RAW RECORD STRUCTURE ===")
print("Keys:", list(sample.keys()))
print("\n--- Pre-Parsed Table (2D Python List, NOT a PDF) ---")
for row in sample["table"]["table"][:5]:
    print(row)

print("\n--- Accompanying Paragraphs ---")
for p in sample["paragraphs"][:2]:
    print(f"[{p['order']}] {p['text']}")

print("\n--- Question & Answer ---")
q = sample["questions"][0]
print("Question:", q["question"])
print("Answer:", q["answer"], "| Scale:", q["scale"], "| Type:", q["answer_type"])