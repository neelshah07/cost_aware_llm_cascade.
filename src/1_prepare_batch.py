import json
import os
import re
import yaml
from datasets import load_dataset
from tqdm import tqdm


def extract_numeric_answer(response_text: str):
    """Extracts the final numeric answer after 'The answer is:' in MetaMathQA."""
    match = re.search(r"The answer is:\s*([+-]?\d+(?:,\d{3})*(?:\.\d+)?)", response_text)
    if match:
        clean_num = match.group(1).replace(",", "")
        try:
            return float(clean_num)
        except ValueError:
            return None
    return None


def main():
    with open("configs/experiment.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    seed = config["project"]["seed"]
    hf_name = config["dataset"]["hf_name"]
    split = config["dataset"]["split"]
    total_samples = config["dataset"]["total_samples"]
    dry_run_samples = config["dataset"]["dry_run_samples"]

    print(f"Loading dataset '{hf_name}' (split='{split}')...")
    dataset = load_dataset(hf_name, split=split)

    # Shuffle deterministically for reproducibility
    dataset = dataset.shuffle(seed=seed)

    records = []
    print("Filtering records with clean numeric ground-truth answers...")
    for idx, row in enumerate(tqdm(dataset)):
        gt_answer = extract_numeric_answer(row["response"])
        if gt_answer is None:
            continue

        query_id = f"math_{len(records):05d}"
        prompt = (
            "Solve the following math problem step by step. "
            "At the very end of your response, write ONLY the final numeric value "
            "in the exact format: FINAL_ANSWER: <number>\n\n"
            f"Problem: {row['query']}"
        )

        records.append({
            "query_id": query_id,
            "problem_type": row.get("type", "unknown"),
            "raw_query": row["query"],
            "prompt": prompt,
            "ground_truth": gt_answer
        })

        if len(records) >= total_samples:
            break

    os.makedirs("data/batch_inputs", exist_ok=True)

    full_path = f"data/batch_inputs/full_batch_{total_samples}.jsonl"
    dry_path = f"data/batch_inputs/dry_run_{dry_run_samples}.jsonl"

    with open(full_path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    with open(dry_path, "w", encoding="utf-8") as f:
        for r in records[:dry_run_samples]:
            f.write(json.dumps(r) + "\n")

    print(f"\nSuccess! Saved {len(records)} formatted queries to: {full_path}")
    print(f"Saved {dry_run_samples} dry-run queries to: {dry_path}")
    print("\nSample record preview:")
    print(json.dumps(records[0], indent=2))


if __name__ == "__main__":
    main()
