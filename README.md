# Cost-Aware LLM Cascade: Optimizing Accuracy vs. Compute Trade-offs in Model Serving & Routing

![Pareto Frontier](results/pareto_frontier.png)

## Problem Statement
Deploying large reasoning LLMs (`openai/gpt-oss-120b`) for every incoming query incurs prohibitive compute costs, even though over half of mathematical reasoning queries can be solved accurately by a compact model (`allam-2-7b`) at roughly one-ninth the cost (`0.113x`). This project investigates whether lightweight, sub-millisecond routing and post-generation cascade verification can dynamically allocate queries between small and large LLMs to optimize the **accuracy-vs-compute Pareto frontier** without sacrificing answer reliability.

---

## One-Command Reproduction
All real paired LLM completions (`N=300` queries, `600` generations) are cached in `data/batch_outputs/` so evaluators can reproduce every metric, bootstrap confidence interval, grader audit, Pareto plot, and telemetry log offline in under 3 seconds:

```bash
pip install -r requirements.txt
python run_pipeline.py
```

---

## System Architecture & Pipeline

| Stage | Script | Purpose & MLOps Responsibility |
| :--- | :--- | :--- |
| **1. Ingestion** | `src/1_prepare_batch.py` | Samples deterministic math word problems from `meta-math/MetaMathQA` (`seed=42`) with standardized prompt formatting. |
| **2. Inference** | `src/run_real_inference.py` | Resumable API batch runner collecting paired responses and token usage across `allam-2-7b` and `openai/gpt-oss-120b`. |
| **3. Evaluation** | `src/2_evaluate.py` | Two-stage deterministic numeric grader (`|pred - gt| <= 1e-3`) + automated 50-row audit exporter (`results/hand_label_audit.csv`). |
| **4. Routing & Sim** | `src/3_train_and_simulate.py` | Trains pure-NumPy Pre-Gen & Post-Gen routers (`src/router_models.py`), sweeps 21 thresholds, and computes 1,000-iter 95% bootstrap CIs. |
| **5. Audit & Telemetry** | `src/4_audit_and_telemetry.py` | Verifies grader consistency and replays holdout traffic through a live gateway logger (`logs/telemetry.jsonl`). |

---

## Experimental Setup & Controlled Variables
* **Dataset:** `300` paired queries from `meta-math/MetaMathQA`, split 80/20 stratified (`N=240` train, `N=60` holdout test).
* **Controlled Variables:** `temperature=0.0`, `max_tokens=1024`, identical prompt wrapper, and locked `seed=42` in `configs/experiment.yaml`.
* **Models & Token Cost Weights:**
  * **Small Model (`allam-2-7b`):** `0.15x` relative token cost (`0.113x` normalized per-query cost).
  * **Large Model (`openai/gpt-oss-120b`, `reasoning_effort="medium"`):** `1.00x` baseline cost.

---

## Key Empirical Results

### 1. Baseline Performance & Oracle Headroom (`N=300`)
* **Always Small (`allam-2-7b`):** `53.67%` accuracy at `0.113x` normalized compute cost.
* **Always Large (`openai/gpt-oss-120b`):** `93.67%` accuracy at `1.000x` compute cost.
* **Oracle Escalation Headroom:** `41.33%` of queries fail on the 7B model and succeed on the 120B model (`5.00%` fail on both).

### 2. Pre-Generation vs. Post-Generation Cascade (`N=60` Holdout)
* **Architecture A — Pre-Generation Router (`ROC-AUC = 0.4697`):** Lexical and structural query features alone cannot predict mid-chain arithmetic errors prior to generation.
* **Architecture B — Post-Generation Cascade (`ROC-AUC = 0.5669`):** Inspecting 7B output signals (token verbosity, tag compliance, hedging keywords, equation density) outperforms random routing across the operating range:

| Operating Mode | Threshold (`tau`) | Escalation Rate | Holdout Accuracy | Normalized Cost | Compute Savings vs. Large |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Always Large Baseline** | `0.00` (Direct) | `100.0%` | `91.67%` | `1.000x` | `0.0%` |
| **Cascade Crossover Trap** | `0.20` | `98.3%` | `91.67%` | `1.126x` | `-12.6%` (Cost Penalty) |
| **High-Accuracy Cascade** | `0.30` | `73.3%` | `85.00%` | `0.940x` | `+6.0%` |
| **Balanced Sweet Spot** | `0.40` | `43.3%` | `71.67%` | `0.653x` | `+34.7%` |
| **Budget Cascade** | `0.55` | `16.7%` | `60.00%` | `0.378x` | `+62.2%` |
| **Always Small Baseline** | `1.00` | `0.0%` | `51.67%` | `0.113x` | `+88.7%` |

### 3. Grader Audit & Production Telemetry
* **Automated Grader Audit (`N=50`):** `100.0%` deterministic parser consistency (`50/50`). Uncovered an **80.0% formatting non-compliance rate** (`FINAL_ANSWER:` omitted) in `allam-2-7b` vs. `2.0%` in `openai/gpt-oss-120b`, validating the necessity of fallback regex extraction.
* **Gateway Telemetry (`tau=0.30`, `N=50` replay):** `0.0324 ms/query` mean router decision latency, `88.00%` observed accuracy, and `0.881x` mean compute cost logged to `logs/telemetry.jsonl`.

---

## Engineering Takeaways & Limitations
* **Sequential Crossover Rule:** Because sequential cascades pay `Cost(Small) + Cost(Large)` upon escalation, total cost exceeds Always-Large (`1.139x` at `tau <= 0.15`) whenever escalation exceeds `~85%`.
* **Limitations:** Free-tier daily API token quotas capped paired evaluation at `300` queries (`60` holdout), yielding wider bootstrap intervals; hosted endpoints also omitted token-level `logprobs`, which would further improve router calibration.

---

## Repository Structure
```text
├── configs/experiment.yaml          # Locked hyperparameters, model IDs, and cost weights
├── data/batch_inputs/               # Deterministic formatted prompt batches
├── data/batch_outputs/              # Real paired completions from 7B and 120B models
├── src/
│   ├── 1_prepare_batch.py           # Dataset ingestion & deterministic prompt formatting
│   ├── 2_evaluate.py                # Automated numeric grader & 50-row audit exporter
│   ├── router_models.py             # Zero-dependency NumPy Pre-Gen & Post-Gen routers
│   ├── 3_train_and_simulate.py      # Pareto threshold sweep & 1,000-iter bootstrap CIs
│   ├── 4_audit_and_telemetry.py     # Grader consistency audit & live gateway telemetry
│   └── run_real_inference.py        # Resumable API batch runner with rate-limit backoff
├── results/
│   ├── pareto_frontier.png          # Cost vs. accuracy curve with 95% bootstrap error bars
│   ├── tradeoff_post_gen.csv        # Full 21-threshold Pareto table
│   └── hand_label_audit.csv         # 50-sample audit sheet
├── logs/telemetry.jsonl             # Structured inference gateway request logs
└── run_pipeline.py                  # Single-command end-to-end reproducibility runner
```
