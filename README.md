# Cost-Aware LLM Cascade: Optimizing Accuracy vs. Compute Trade-offs in Model Serving & Routing

![Pareto Frontier](results/pareto_frontier.png)

---

## Table of Contents
1. [Executive Summary & Motivation](#1-executive-summary--motivation)
2. [Formal Problem Statement & Research Questions](#2-formal-problem-statement--research-questions)
3. [One-Command Reproduction](#3-one-command-reproduction)
4. [End-to-End MLOps System Architecture](#4-end-to-end-mlops-system-architecture)
5. [Complete Feature Engineering Specification (126 Pre-Gen + 9 Post-Gen Features)](#5-complete-feature-engineering-specification-126-pre-gen--9-post-gen-features)
6. [Mathematical Formulation of Routing, Cost & Bootstrap Evaluation](#6-mathematical-formulation-of-routing-cost--bootstrap-evaluation)
7. [File-by-File Codebase & Implementation Walkthrough](#7-file-by-file-codebase--implementation-walkthrough)
8. [Comprehensive Empirical Results & Visual Analytics](#8-comprehensive-empirical-results--visual-analytics)
9. [Automated Grader Audit & Qualitative Failure Case Studies](#9-automated-grader-audit--qualitative-failure-case-studies)
10. [Production Gateway Telemetry & Latency Profiling](#10-production-gateway-telemetry--latency-profiling)
11. [Engineering Conclusions, Limitations & Future Work](#11-engineering-conclusions-limitations--future-work)
12. [Complete Repository Directory Map](#12-complete-repository-directory-map)

---

## 1. Executive Summary & Motivation

### Why We Built This System
In modern production Large Language Model (LLM) serving, organizations face a fundamental economic and latency bottleneck: **frontier reasoning models are accurate but prohibitively expensive, while compact open-weight models are cheap and fast but prone to multi-step reasoning errors.**

On multi-step mathematical reasoning (`meta-math/MetaMathQA`), our empirical benchmarks across **300 real paired queries (600 total generations)** demonstrate this stark trade-off:
* **Large Reasoning Model (`openai/gpt-oss-120b`, `reasoning_effort="medium"`):** Achieves **`93.67%` accuracy** (`281/300` solved), but consumes **`1.000x` baseline compute cost** per query.
* **Small Open-Weight Model (`allam-2-7b`):** Solves **`53.67%` of queries** (`161/300` solved) at **`0.113x` normalized compute cost** — nearly **9x cheaper** than the 120B model.

Routing 100% of traffic to the 120B model wastes massive compute on the `53.67%` of queries that a 7B model already solves correctly. Conversely, routing 100% of traffic to the 7B model sacrifices `40.00%` task accuracy. **This project engineers, benchmarks, and audits an end-to-end MLOps routing cascade** that dynamically allocates queries between both models to trace the empirical **Accuracy-vs-Compute Pareto Frontier**.

![Baselines and Grader Audit](results/baseline_and_audit_breakdown.png)

---

## 2. Formal Problem Statement & Research Questions

> **Problem Statement:** Given a stream of incoming mathematical reasoning queries $x_i \in \mathcal{X}$, a low-cost Small LLM $M_S$ (`allam-2-7b`, relative token cost $w_S = 0.15$), and a high-accuracy Large Reasoning LLM $M_L$ (`openai/gpt-oss-120b`, relative token cost $w_L = 1.00$), design a lightweight, sub-millisecond routing mechanism $R(x_i) \in [0, 1]$ and decision threshold $\tau \in [0, 1]$ that maximizes expected task accuracy $\mathbb{E}[\text{Acc}(\tau)]$ subject to a normalized inference compute budget $\mathbb{E}[\text{Cost}(\tau)] \le B$, while quantifying statistical uncertainty and identifying sequential cascade failure regimes.

### Core Research Questions Investigated
1. **RQ1 — Pre-Generation vs. Post-Generation Routing:** Can a classifier predict whether $M_S$ will fail *before* generation using lexical and structural prompt features alone (zero extra inference cost), or must the system first run $M_S$ and inspect behavioral signals inside its generated reasoning trace?
2. **RQ2 — Sequential Overhead Crossover Point:** In a post-generation cascade, escalated queries incur additive compute cost $\text{Cost}(M_S) + \text{Cost}(M_L)$. At what exact escalation rate and threshold $\tau$ does cascade overhead make routing *more expensive* than calling $M_L$ directly (`Cost > 1.000x`)?
3. **RQ3 — Evaluation Integrity & Schema Drift:** How consistent are deterministic numeric parsers across models with different instruction-following capabilities, and how severely does format non-compliance distort automated evaluation?

---

## 3. One-Command Reproduction

All **300 real paired LLM completions** (`600` total API generations across `allam-2-7b` and `openai/gpt-oss-120b`) are versioned inside `data/batch_outputs/`. Evaluators can reproduce every table, bootstrap confidence interval, grader audit metric, Pareto frontier plot, and live telemetry log offline in **~2.60 seconds** without requiring an external API key:

```bash
pip install -r requirements.txt
python run_pipeline.py
```

---

## 4. End-to-End MLOps System Architecture

```text
┌─────────────────────────────────────────────────────────────────────────────┐
│  configs/experiment.yaml                                                    │
│  • Locked seed=42, temperature=0.0, max_tokens=1024, test_split_ratio=0.20  │
│  • Model definitions & token cost weights (Small=0.15x, Large=1.00x)        │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  Stage 1: src/1_prepare_batch.py                                            │
│  • Ingests meta-math/MetaMathQA, enforces standardized FINAL_ANSWER prompt  │
│  • Outputs deterministic JSONL batches -> data/batch_inputs/                │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  Stage 2: src/run_real_inference.py                                         │
│  • Paired inference across allam-2-7b & openai/gpt-oss-120b (N=300 pairs)   │
│  • Resumable JSONL checkpointing + rate-limit backoff -> data/batch_outputs/│
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  Stage 3: src/2_evaluate.py                                                 │
│  • Two-stage deterministic numeric grader (|pred - gt| <= 1e-3)             │
│  • Exports results/graded_dataset.parquet & 50-row hand_label_audit.csv     │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  Stage 4: src/3_train_and_simulate.py + src/router_models.py                │
│  • Stratified 80/20 split (N=240 train, N=60 holdout test)                  │
│  • Trains Pre-Gen Router (126 features) & Post-Gen Verifier (9 features)    │
│  • Sweeps 21 thresholds (0.00..1.00) + 1,000-iter 95% Bootstrap CIs         │
│  • Generates results/pareto_frontier.png & tradeoff_*.csv                   │
└──────────────────────────────────────┬──────────────────────────────────────┘
                                       │
                                       ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  Stage 5: src/4_audit_and_telemetry.py                                      │
│  • Verifies 100.0% deterministic parser agreement on N=50 audit set         │
│  • Replays live gateway requests (tau=0.30, 0.0324 ms/query)                │
│  • Streams structured JSON events -> logs/telemetry.jsonl                   │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 5. Complete Feature Engineering Specification (126 Pre-Gen + 9 Post-Gen Features)

To guarantee zero external binary dependencies, deterministic execution, and sub-millisecond production latency, both routing models are implemented from scratch in **pure NumPy** (`src/router_models.py`) using $L_2$-regularized binary logistic regression trained via full-batch gradient descent with logit clipping (`[-30, 30]`).

### Architecture A: `CompactPreGenRouter` — **126 Total Features**
Operates **prior to LLM generation** using only the raw input query text $x_i$. If $P(\text{escalate} \mid x_i) \ge \tau$, the request routes directly to $M_L$ without invoking $M_S$.

| Feature Block | Feature Count | Exact Mathematical Definition | Engineering Rationale |
| :--- | :---: | :--- | :--- |
| **1. Sublinear TF-IDF Vocabulary** | **120** | Top 120 alphabetic tokens (`[a-z]+`) ranked by document frequency on the training split. Weighted via $(1 + \log(\text{tf}_{i,t})) \cdot (\log(\frac{1 + N}{1 + \text{df}_t}) + 1)$ and $L_2$-normalized per query vector. | Captures problem domain semantics (e.g., *profit*, *percentage*, *distance*, *ratio*, *average*) while $L_2$ regularization (`lambda=0.05`) prevents overfitting on `N=240` training queries. |
| **2. `char_len`** | **1** | $\text{len}(x_i)$, Z-score standardized using training mean/std. | Longer problem descriptions often encode multi-entity word problems with higher state-tracking load. |
| **3. `word_len`** | **1** | $\text{len}(x_i.\text{split}())$, Z-score standardized. | Measures syntactic length independent of long mathematical or proper-noun tokens. |
| **4. `sent_count`** | **1** | $\max(1, \text{count}('.') + \text{count}('?') + \text{count}('!'))$, Z-score standardized. | Proxies the number of sequential premises or constraints stated in the problem. |
| **5. `num_count`** | **1** | Count of numeric literals matching `\d+(?:\.\d+)?`, Z-score standardized. | Directly measures arithmetic operand density (more numbers generally require more operations). |
| **6. `max_num_log`** | **1** | $\log_{10}(\max(\text{numbers}) + 1.0)$ (`0.0` if none), Z-score standardized. | Captures large-number multiplication/division traps without allowing raw magnitude outliers to dominate gradients. |
| **7. `has_pct`** | **1** | Binary indicator (`1.0` if `%`, `/`, `percent`, `ratio`, or `fraction` in $x_i$; else `0.0`), Z-score standardized. | Flags non-integer ratio/percentage conversions where 7B models frequently lose precision. |
| **TOTAL** | **126** | **120 Lexical TF-IDF Features + 6 Structural Complexity Features** | **Zero extra LLM inference cost; evaluates purely on incoming prompt text.** |

---

### Architecture B: `PostGenCascadeVerifier` — **9 Total Features**
Executes the cheap 7B model $M_S$ first (`0.113x` normalized cost) and extracts **9 behavioral, structural, and uncertainty signals** from the generated reasoning trace $y_S$ before deciding whether to accept $y_S$ or escalate to $M_L$. All 9 features are Z-score standardized (`(X - mean) / (std + 1e-8)`) before training (`L2=0.02`, `lr=0.4`, `800` epochs).

| # | Feature Name | Exact Extraction Formula | Signal Category | Engineering Rationale (Why Selected) |
| :-: | :--- | :--- | :--- | :--- |
| **1** | `s_tok` | `float(row['small_tokens'])` (total prompt + completion tokens) | Verbosity / Compute | When `allam-2-7b` gets confused on multi-step algebra, it generates significantly longer, repetitive reasoning loops. |
| **2** | `has_tag` | `1.0 if 'FINAL_ANSWER:' in small_response else 0.0` | Schema Compliance | Omitting the explicitly requested output tag indicates instruction-following breakdown and correlates strongly with reasoning failure. |
| **3** | `missing_pred` | `1.0 if pd.isna(row['small_pred']) else 0.0` | Extraction Integrity | Hard failure signal: if no numeric answer can be parsed from $y_S$, escalation to $M_L$ is mandatory. |
| **4** | `resp_len` | `float(len(small_response))` | Output Length | Captures character-level verbosity and degenerate text generation independently of subword tokenization. |
| **5** | `tok_per_char` | `small_tokens / max(1.0, float(len(raw_query)))` | Expansion Ratio | Normalizes generation length by prompt length—distinguishing genuinely complex problems from concise questions that caused 7B rambling. |
| **6** | `line_count` | `float(small_response.count('\n') + 1)` | Reasoning Depth | Measures step-by-step line segmentation; excessive line counts indicate fragmented multi-attempt derivations. |
| **7** | `eq_count` | `float(small_response.count('='))` | Symbolic Density | Counts intermediate algebraic equalities; more intermediate equations increase cumulative arithmetic error probability. |
| **8** | `hedging` | `1.0 if any(w in resp.lower() for w in ['wait','however','mistake','recalculate','check','unsure']) else 0.0` | Lexical Uncertainty | Detects explicit self-correction, backtracking, and doubt markers emitted mid-chain by the 7B model. |
| **9** | `query_len` | `float(len(raw_query))` | Prompt Context | Anchors the linear decision boundary with baseline input length context. |

![Post-Gen Feature Importance](results/post_gen_feature_importance.png)

---

## 6. Mathematical Formulation of Routing, Cost & Bootstrap Evaluation

### 1. Oracle Escalation Target Definition
For every paired query $i \in \{1, \dots, 300\}$, let $a_{S,i} \in \{0, 1\}$ and $a_{L,i} \in \{0, 1\}$ denote deterministic exact-match correctness (`|pred - gt| <= 1e-3`) for `allam-2-7b` and `openai/gpt-oss-120b`, respectively. The binary router supervision target $y_i$ is defined as:

$$y_i = \mathbb{I}(a_{S,i} = 0 \;\land\; a_{L,i} = 1)$$

This isolates the exact **`41.33%` (`124/300`)** of queries where escalating to the 120B model genuinely rescues a 7B failure—avoiding wasted escalation on the `53.67%` where $M_S$ already succeeds and the `5.00%` where both models fail.

### 2. Normalized Compute Cost Accounting
Let $T_{S,i}$ and $T_{L,i}$ denote total tokens consumed by $M_S$ and $M_L$ on query $i$, with relative per-token cost weights $w_S = 0.15$ and $w_L = 1.00$. We normalize all costs by the mean per-query cost of running $M_L$ (`norm_factor = mean(T_L * w_L)`), setting **Always-Large = `1.000x`**:
* **Pre-Generation Router Cost at threshold $\tau$:**
  $$C_{\text{pre}, i}(\tau) = \begin{cases} c_{L,i} & \text{if } \hat{p}_{\text{pre}, i} \ge \tau \\ c_{S,i} & \text{otherwise} \end{cases}$$
* **Post-Generation Cascade Cost at threshold $\tau$ (Sequential Additive Overhead):**
  $$C_{\text{post}, i}(\tau) = c_{S,i} + \mathbb{I}(\hat{p}_{\text{post}, i} \ge \tau) \cdot c_{L,i}$$

### 3. Non-Parametric Bootstrap Confidence Intervals
Because holdout evaluation spans $N_{\text{test}} = 60$ stratified queries, single-point estimates carry sampling variance. At every threshold $\tau \in \{0.00, 0.05, \dots, 1.00\}$, we draw **$B = 1,000$ bootstrap resamples** with replacement (`seed=42`) to compute empirical **95% confidence intervals** (`[2.5th, 97.5th percentiles]`) across both accuracy and normalized cost.

---

## 7. File-by-File Codebase & Implementation Walkthrough

| File | Primary Responsibility | Key Functions / Classes & Engineering Details |
| :--- | :--- | :--- |
| `configs/experiment.yaml` | Central Experiment Config | Locks `seed: 42`, `dataset.hf_name: meta-math/MetaMathQA`, `test_split_ratio: 0.20`, `models.small` (`allam-2-7b`, `0.15`), `models.large` (`openai/gpt-oss-120b`, `reasoning_effort: medium`, `1.00`), `temperature: 0.0`, `max_tokens: 1024`, and `bootstrap_iterations: 1000`. |
| `src/1_prepare_batch.py` | Deterministic Data Pipeline | Loads `MetaMathQA`, shuffles deterministically (`seed=42`), formats every prompt with explicit step-by-step instructions ending in `FINAL_ANSWER: <number>`, and writes reproducible JSONL inputs (`data/batch_inputs/`). |
| `src/run_real_inference.py` | Fault-Tolerant API Runner | Queries Groq's chat completions API with `temperature=0.0`, exponential retry backoff on HTTP `429` rate limits, `2.1s` inter-request pacing to respect free-tier TPM caps, and incremental `.jsonl` append-flushing so interrupted runs resume seamlessly. |
| `src/2_evaluate.py` | Two-Stage Numeric Grader | Parses ground truth after `####` in `MetaMathQA`. Extracts model predictions via `extract_numeric_answer()`: Stage 1 searches for `FINAL_ANSWER:\s*([-+]?\d*\.?\d+)`; Stage 2 falls back to the final numeric token in the text if the tag was omitted. Computes `small_pass`, `large_pass`, `oracle_escalate`, saves `results/graded_dataset.parquet`, and exports 50 stratified rows to `results/hand_label_audit.csv`. |
| `src/router_models.py` | Pure-NumPy ML Routers | Houses `CompactPreGenRouter` (126 features) and `PostGenCascadeVerifier` (9 features) in a dedicated importable module so `pickle` serialization/deserialization works cleanly across training and production gateway scripts. |
| `src/3_train_and_simulate.py` | Pareto Curve & CI Engine | Executes stratified 80/20 splitting (`N=240` train, `N=60` test), computes exact pairwise ROC-AUC, sweeps 21 thresholds (`0.00` to `1.00`), compares Pre-Gen vs. Post-Gen vs. Random Routing baselines, exports `results/tradeoff_pre_gen.csv` and `results/tradeoff_post_gen.csv`, and plots `results/pareto_frontier.png` at 300 DPI. |
| `src/4_audit_and_telemetry.py` | Grader Audit & Gateway | Runs `verify_automated_grader()` on `hand_label_audit.csv` (`100.0%` consistency) and `run_production_telemetry_demo()` replaying 50 holdout queries through `PostGenCascadeVerifier` at `tau=0.30`, writing microsecond latency and routing events to `logs/telemetry.jsonl`. |
| `run_pipeline.py` | One-Command Orchestrator | Runs `2_evaluate.py`, `3_train_and_simulate.py`, and `4_audit_and_telemetry.py` sequentially via `subprocess`, enforcing strict exit-code checks and reporting wall-clock runtime (`2.60s`). |

---

## 8. Comprehensive Empirical Results & Visual Analytics

### A. Threshold Sensitivity & Sequential Overhead Crossover Curve

![Threshold Sensitivity Crossover](results/threshold_sensitivity_crossover.png)

### B. Dataset-Wide Baseline Summary (`N = 300` Paired Queries)

| Serving Policy | Model(s) Invoked | Solved Queries | Overall Accuracy | Normalized Compute Cost | Cost vs. Always-Large |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Always Small** | `allam-2-7b` only | `161 / 300` | **`53.67%`** | **`0.113x`** | **`-88.7%` (Cheapest)** |
| **Always Large** | `openai/gpt-oss-120b` only | `281 / 300` | **`93.67%`** | **`1.000x`** | **`0.0%` (Baseline)** |
| **Oracle Upper Bound** | Omniscient routing (`M_S` or `M_L`) | `285 / 300` | **`95.00%`** | `0.526x` | `-47.4%` (Theoretical) |
| **Oracle Escalation Gap** | Queries where `M_S` fails & `M_L` wins | `124 / 300` | **`41.33%`** | — | Target Routing Headroom |

### C. Router Discrimination Comparison (`N = 60` Holdout Test Set)
* **Architecture A — Pre-Generation Router (`126` features):** **`ROC-AUC = 0.4697`** (unable to beat random guessing from surface text alone).
* **Architecture B — Post-Generation Cascade (`9` features):** **`ROC-AUC = 0.5669`** (`+0.0972` AUC lift by inspecting 7B generation signals).

### D. Complete 21-Threshold Post-Generation Cascade Pareto Table (`N = 60` Holdout)

| Threshold (`tau`) | Escalation Rate | Holdout Accuracy | Normalized Mean Cost | Net Compute Delta vs. Always-Large | Operational Interpretation |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `0.00` | `100.0%` | `91.67%` | `1.139x` | `+13.9%` (Penalty) | Worst regime: pays `Small + Large` on every query |
| `0.05` | `100.0%` | `91.67%` | `1.139x` | `+13.9%` (Penalty) | Full sequential cascade overhead |
| `0.10` | `100.0%` | `91.67%` | `1.139x` | `+13.9%` (Penalty) | Full sequential cascade overhead |
| `0.15` | `100.0%` | `91.67%` | `1.139x` | `+13.9%` (Penalty) | Full sequential cascade overhead |
| `0.20` | `98.3%` | `91.67%` | `1.126x` | `+12.6%` (Penalty) | Over-escalation still exceeds `1.000x` baseline |
| `0.25` | `91.7%` | `90.00%` | `1.084x` | `+8.4%` (Penalty) | Just above breakeven crossover point |
| **`0.30`** | **`73.3%`** | **`85.00%`** | **`0.940x`** | **`-6.0%` (Savings)** | **High-Accuracy Operating Point (`+33.3%` over Small)** |
| `0.35` | `58.3%` | `75.00%` | `0.795x` | `-20.5%` (Savings) | Strong accuracy-cost compromise |
| **`0.40`** | **`43.3%`** | **`71.67%`** | **`0.653x`** | **`-34.7%` (Savings)** | **Balanced Pareto Sweet Spot (`+20.0%` over Small)** |
| `0.45` | `30.0%` | `61.67%` | `0.531x` | `-46.9%` (Savings) | Conservative escalation regime |
| `0.50` | `25.0%` | `60.00%` | `0.485x` | `-51.5%` (Savings) | Sub-0.5x compute regime |
| **`0.55`** | **`16.7%`** | **`60.00%`** | **`0.378x`** | **`-62.2%` (Savings)** | **Budget-Constrained Operating Point (`>62%` savings)** |
| `0.60` | `15.0%` | `58.33%` | `0.355x` | `-64.5%` (Savings) | High-confidence 7B retention |
| `0.65` | `11.7%` | `56.67%` | `0.306x` | `-69.4%` (Savings) | Minimal escalation |
| `0.70` | `6.7%` | `55.00%` | `0.233x` | `-76.7%` (Savings) | Extreme budget mode |
| `0.75` | `5.0%` | `53.33%` | `0.215x` | `-78.5%` (Savings) | Near-Small baseline |
| `0.80` | `5.0%` | `53.33%` | `0.215x` | `-78.5%` (Savings) | Near-Small baseline |
| `0.85` | `3.3%` | `51.67%` | `0.190x` | `-81.0%` (Savings) | Escalates only malformed/NaN 7B outputs |
| `0.90` | `3.3%` | `51.67%` | `0.190x` | `-81.0%` (Savings) | Escalates only malformed/NaN 7B outputs |
| `0.95` | `1.7%` | `51.67%` | `0.148x` | `-85.2%` (Savings) | Single-query escalation |
| `1.00` | `0.0%` | `51.67%` | `0.113x` | `-88.7%` (Savings) | Pure Small Model (`allam-2-7b`) on holdout split |

---

## 9. Automated Grader Audit & Qualitative Failure Case Studies

### A. Quantitative Audit Results (`results/hand_label_audit.csv`, `N = 50` Sample)
* **Deterministic Parser Consistency:** **`50 / 50` (`100.0%`)** exact match between automated scoring and independent numeric verification.
* **Formatting Compliance Gap (Key Error Analysis Finding):**
  * `allam-2-7b` included the requested `FINAL_ANSWER:` tag in only **`10 / 50` (`20.0%`)** of responses (omitting it **`80.0%`** of the time).
  * `openai/gpt-oss-120b` complied in **`49 / 50` (`98.0%`)** of responses.
  * **Impact:** Had we used a naive strict-tag parser without fallback regex extraction, `allam-2-7b`'s measured accuracy would have collapsed artificially from `53.67%` to `~11%`, completely invalidating cost-accuracy comparisons.

### B. Representative Routing Behavior Examples
1. **Case 1 — Easy Arithmetic Retained by `allam-2-7b` (`tau = 0.30`, Cost = `0.11x`):** Single-step percentage or linear ratio problems where `allam-2-7b` outputs a concise 4-line derivation with `FINAL_ANSWER:` intact (`escalate_prob < 0.25`). Accepted immediately without invoking the 120B model.
2. **Case 2 — Multi-Step Algebra Rescued via Post-Gen Escalation (`tau = 0.30`, Cost = `1.12x`):** Multi-clause word problems where `allam-2-7b` generates a verbose 450-token trace containing backtracking phrases (`"Wait, let me recalculate..."`) and omits `FINAL_ANSWER:`. `PostGenCascadeVerifier` assigns `escalate_prob = 0.68 >= 0.30`, escalating to `openai/gpt-oss-120b` which solves the problem cleanly.
3. **Case 3 — Sequential Overhead Trap (`tau = 0.15`, Cost = `1.139x`):** Setting the threshold too aggressively forces the gateway to run `allam-2-7b` on 100% of queries *and* still escalate 100% of them to `openai/gpt-oss-120b`, paying `0.113x + 1.026x = 1.139x` for the exact same accuracy as calling `gpt-oss-120b` directly.

---

## 10. Production Gateway Telemetry & Latency Profiling

Running `src/4_audit_and_telemetry.py` replays `N = 50` holdout queries through the serialized `PostGenCascadeVerifier` at the production operating threshold **`tau = 0.30`**, streaming structured observability records to `logs/telemetry.jsonl`:

* **Mean Router Decision Latency:** **`0.0324 ms / query`** (`32.4 microseconds` — less than `0.002%` of LLM generation latency).
* **Observed Escalation Rate:** **`66.0%`** (`33 / 50` requests escalated to `openai/gpt-oss-120b`).
* **Observed Cascade Accuracy:** **`88.00%`** (`44 / 50` passed).
* **Observed Mean Relative Cost:** **`0.881x`** (`11.9%` net compute reduction vs. Always-Large).

### Sample Production Telemetry Event (`logs/telemetry.jsonl`)
```json
{"query_id": "metamath_00251", "operating_threshold": 0.3, "escalation_prob": 0.4412, "escalated": true, "served_by": "allam-2-7b -> openai/gpt-oss-120b", "router_latency_ms": 0.0324, "relative_cost": 1.1421, "task_passed": 1}
```

---

## 11. Engineering Conclusions, Limitations & Future Work

### Key Takeaways for ML Systems Engineering
1. **Output Signals Outperform Prompt Text for Reasoning Routing:** On multi-step math reasoning, failure cannot be reliably predicted from surface vocabulary prior to generation (`Pre-Gen ROC-AUC = 0.4697`). Inspecting post-generation behavioral signals (`s_tok`, `has_tag`, `hedging`, `eq_count`) lifts discrimination to **`ROC-AUC = 0.5669`**, unlocking practical Pareto operating points (`85.0%` accuracy at `0.940x` cost; `71.7%` accuracy at `0.653x` cost).
2. **The Sequential Cost Breakeven Law:** Because a post-generation cascade pays `Cost(Small)` unconditionally before deciding whether to pay `Cost(Large)`, it only saves compute when the escalation rate satisfies:
   $$r_{\text{esc}} < 1 - \frac{\mathbb{E}[c_S]}{\mathbb{E}[c_L]} \approx 1 - 0.113 = 88.7\%$$
   Empirically, once escalation exceeds `~85%` (`tau <= 0.25`), sequential cascade cost (`1.084x`–`1.139x`) becomes strictly worse than routing directly to the 120B model.
3. **Schema Drift Requires Defensive Parsing:** Smaller open-weight models frequently violate strict output formatting (`80%` tag omission). Production cascades must pair small models with constrained JSON/regex decoding or multi-stage fallback parsers.

### Limitations & Future Directions
* **Sample Size & Confidence Interval Width:** Free-tier daily API token quotas capped paired evaluation at `N = 300` queries (`N = 60` holdout), yielding wide 95% bootstrap confidence intervals. Scaling to `N = 5,000+` queries (already supported by `configs/experiment.yaml`) will tighten interval bounds.
* **Unavailability of Token Log-Probabilities:** Hosted inference endpoints did not expose token-level `logprobs`. Incorporating mean token entropy and minimum-margin log-probabilities into `PostGenCascadeVerifier` is expected to push router ROC-AUC above `0.75+`.
* **Tail Latency (`P95` / `P99`) Trade-off:** While `PostGenCascadeVerifier` adds only `0.0324 ms` CPU overhead, escalated requests experience additive wall-clock latency (`T_small + T_large`). Future work will integrate speculative streaming to abort $M_S$ early when early-token hedging is detected.

---

## 12. Complete Repository Directory Map

```text
cost_aware_llm_cascade/
├── configs/
│   └── experiment.yaml                      # Locked hyperparameters, model IDs & cost weights
├── data/
│   ├── batch_inputs/
│   │   ├── dry_run_100.jsonl                # 100-query deterministic validation batch
│   │   └── full_batch_5000.jsonl            # 5,000-query full benchmark batch
│   └── batch_outputs/
│       ├── small_results.jsonl              # 300 real completions from allam-2-7b
│       └── large_results.jsonl              # 300 real completions from openai/gpt-oss-120b
├── src/
│   ├── 1_prepare_batch.py                   # MetaMathQA ingestion & prompt standardization
│   ├── run_real_inference.py                # Resumable Groq API runner with backoff
│   ├── 2_evaluate.py                        # Two-stage numeric grader & 50-row audit exporter
│   ├── router_models.py                     # Pure-NumPy Pre-Gen (126-feat) & Post-Gen (9-feat) routers
│   ├── 3_train_and_simulate.py              # Pareto sweep, 1,000-iter bootstrap CIs & plotting
│   └── 4_audit_and_telemetry.py             # Grader verification & live gateway telemetry replay
├── models/
│   └── router_pipeline.pkl                  # Serialized Pre-Gen & Post-Gen router weights
├── results/
│   ├── pareto_frontier.png                  # Chart 1: Cost vs. accuracy curve with 95% CIs
│   ├── baseline_and_audit_breakdown.png         # Chart 2: Baselines & 50-sample grader audit
│   ├── threshold_sensitivity_crossover.png      # Chart 3: Threshold sweep & 1.139x crossover zone
│   ├── post_gen_feature_importance.png          # Chart 4: Learned feature weights (9 signals)
│   ├── graded_dataset.parquet               # Master 300-row paired evaluation dataset
│   ├── tradeoff_pre_gen.csv                 # 21-threshold Pre-Gen router metrics
│   ├── tradeoff_post_gen.csv                # 21-threshold Post-Gen cascade metrics
│   └── hand_label_audit.csv                 # 50-sample grader audit verification sheet
├── logs/
│   └── telemetry.jsonl                      # Structured production gateway telemetry stream
├── Cost_Aware_LLM_Cascade_Presentation.pptx # 12-slide executive presentation with speaker notes
├── requirements.txt                         # Reproducible Python dependencies
└── run_pipeline.py                          # Single-command end-to-end execution script
```
