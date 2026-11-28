import argparse
import json
import os
import time
import urllib.error
import urllib.request
import yaml
from tqdm import tqdm


GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"


def call_groq(api_key: str, model: str, prompt: str, temperature: float, max_tokens: int, reasoning_effort: str = None):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "User-Agent": "MLOps-Cascade-Project/1.0",
    }
    req = urllib.request.Request(
        GROQ_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )

    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
                choice = body["choices"][0]["message"]["content"]
                usage = body.get("usage", {})
                return {
                    "response_text": choice,
                    "prompt_tokens": usage.get("prompt_tokens", 0),
                    "completion_tokens": usage.get("completion_tokens", 0),
                }
        except urllib.error.HTTPError as e:
            err_msg = e.read().decode("utf-8", errors="ignore")
            if e.code == 429:
                if "tokens per day" in err_msg.lower() or "tpd" in err_msg.lower():
                    raise RuntimeError(f"Daily token quota reached for {model}. Progress is saved! Resume tomorrow or run evaluate now.\nDetails: {err_msg}")
                wait_sec = 8 * (attempt + 1)
                time.sleep(wait_sec)
            else:
                raise RuntimeError(f"HTTP {e.code}: {err_msg}")
        except Exception:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("Failed after 6 retries due to per-minute rate limits or network errors.")


def run_model_batch(api_key: str, model_cfg: dict, records: list, out_path: str, temp: float, max_tokens: int):
    model_name = model_cfg["name"]
    effort = model_cfg.get("reasoning_effort")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    completed_ids = set()
    if os.path.exists(out_path):
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    completed_ids.add(json.loads(line)["query_id"])

    remaining = [r for r in records if r["query_id"] not in completed_ids]
    print(f"\n[{model_name} | effort={effort}] Completed: {len(completed_ids)} | Remaining: {len(remaining)}")

    with open(out_path, "a", encoding="utf-8") as f:
        for r in tqdm(remaining, desc=model_name):
            res = call_groq(api_key, model_name, r["prompt"], temp, max_tokens, reasoning_effort=effort)
            out_row = {
                "query_id": r["query_id"],
                "model": model_name,
                "response_text": res["response_text"],
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
            }
            f.write(json.dumps(out_row) + "\n")
            f.flush()
            time.sleep(2.1)  # Keeps TPM safely under Groq's 8,000 tokens/min free-tier cap


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=350, help="Number of queries to run on real LLMs")
    parser.add_argument("--fresh", action="store_true", help="Clear existing output files before running")
    args = parser.parse_args()

    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        raise EnvironmentError("GROQ_API_KEY not found! Set it via: $env:GROQ_API_KEY='gsk_...'")

    with open("configs/experiment.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    total_samples = config["dataset"]["total_samples"]
    input_path = f"data/batch_inputs/full_batch_{total_samples}.jsonl"
    small_out = "data/batch_outputs/small_results.jsonl"
    large_out = "data/batch_outputs/large_results.jsonl"

    if args.fresh:
        for p in [small_out, large_out]:
            if os.path.exists(p):
                os.remove(p)
        print("Cleared old result files.")

    with open(input_path, "r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f][: args.limit]

    temp = config["generation"]["temperature"]
    max_tok = config["generation"]["max_tokens"]

    run_model_batch(api_key, config["models"]["small"], records, small_out, temp, max_tok)
    run_model_batch(api_key, config["models"]["large"], records, large_out, temp, max_tok)
    print("\nReal LLM inference complete!")


if __name__ == "__main__":
    main()
