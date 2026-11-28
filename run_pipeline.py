import subprocess
import sys
import time


STEPS = [
    ("Step 1: Deterministic Evaluation & Audit Export", [sys.executable, "src/2_evaluate.py"]),
    ("Step 2: Router Training & Pareto Frontier Simulation", [sys.executable, "src/3_train_and_simulate.py"]),
    ("Step 3: Grader Verification & Production Telemetry Replay", [sys.executable, "src/4_audit_and_telemetry.py"]),
]


def main():
    start = time.perf_counter()
    print("============================================================")
    print("  COST-AWARE LLM CASCADE - REPRODUCIBLE MLOPS PIPELINE")
    print("============================================================")

    for title, cmd in STEPS:
        print(f"\n>>> {title}")
        res = subprocess.run(cmd)
        if res.returncode != 0:
            print(f"Pipeline failed at: {title}")
            sys.exit(res.returncode)

    elapsed = time.perf_counter() - start
    print("\n============================================================")
    print(f"  PIPELINE COMPLETE IN {elapsed:.2f}s")
    print("  Artifacts ready in: results/pareto_frontier.png & logs/telemetry.jsonl")
    print("============================================================")


if __name__ == "__main__":
    main()
