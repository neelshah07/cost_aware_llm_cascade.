# Cost-Aware LLM Cascade: Accuracy vs. Compute Trade-offs in Model Routing

An end-to-end MLOps and ML Systems Engineering project evaluating routing between a small open-weight LLM (allam-2-7b) and a large reasoning LLM (openai/gpt-oss-120b) on mathematical reasoning (meta-math/MetaMathQA).

## One-Command Reproduction

    pip install -r requirements.txt
    python run_pipeline.py

## Key Results (N=300 Real Paired Queries)
- Baselines: allam-2-7b = 53.67% accuracy (0.113x cost) | openai/gpt-oss-120b = 93.67% accuracy (1.000x cost) | Oracle escalation headroom = 41.33%.
- Pre-Gen vs. Post-Gen Routing: Pre-generation text routing achieves ROC-AUC = 0.4697, whereas Post-generation cascade verification achieves ROC-AUC = 0.5669 (85.00% holdout accuracy at 0.940x cost at tau = 0.30; 71.67% accuracy at 0.653x cost at tau = 0.40).
- System Crossover: At tau <= 0.20, sequential escalation costs 1.139x (13.9% more expensive than Always-Large).
- Automated Grader Audit (N=50): 100.0% deterministic parser consistency; uncovered an 80.0% FINAL_ANSWER tag omission rate in allam-2-7b vs. 2.0% in openai/gpt-oss-120b.
- Gateway Telemetry: 0.0324 ms/query mean router overhead (logs/telemetry.jsonl).
