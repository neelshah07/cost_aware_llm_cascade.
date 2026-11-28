import os
import pickle
import sys
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.router_models import CompactPreGenRouter, PostGenCascadeVerifier


def compute_roc_auc(y_true, y_score):
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    wins = np.sum(pos[:, None] > neg[None, :]) + 0.5 * np.sum(pos[:, None] == neg[None, :])
    return float(wins / (len(pos) * len(neg)))


def stratified_split(df, test_ratio=0.20, seed=42):
    rng = np.random.default_rng(seed)
    train_idx, test_idx = [], []
    for _, group in df.groupby("oracle_escalate"):
        idx = group.index.to_numpy().copy()
        rng.shuffle(idx)
        n_test = int(round(len(idx) * test_ratio))
        test_idx.extend(idx[:n_test])
        train_idx.extend(idx[n_test:])
    return df.loc[sorted(train_idx)].reset_index(drop=True), df.loc[sorted(test_idx)].reset_index(drop=True)


def compute_bootstrap_ci(y_acc, y_cost, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_acc)
    acc_means = np.empty(n_boot)
    cost_means = np.empty(n_boot)

    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        acc_means[i] = y_acc[idx].mean()
        cost_means[i] = y_cost[idx].mean()

    acc_low, acc_high = np.percentile(acc_means, [2.5, 97.5])
    cost_low, cost_high = np.percentile(cost_means, [2.5, 97.5])

    return {
        "acc_mean": float(y_acc.mean()),
        "acc_ci_low": float(acc_low),
        "acc_ci_high": float(acc_high),
        "cost_mean": float(y_cost.mean()),
        "cost_ci_low": float(cost_low),
        "cost_ci_high": float(cost_high),
    }


def main():
    with open("configs/experiment.yaml", "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    seed = config["project"]["seed"]
    test_ratio = config["dataset"]["test_split_ratio"]
    small_unit_cost = config["models"]["small"]["relative_cost_per_token"]
    large_unit_cost = config["models"]["large"]["relative_cost_per_token"]
    n_boot = config["routing"]["bootstrap_iterations"]

    df = pd.read_parquet("results/graded_dataset.parquet")

    raw_small_cost = df["small_tokens"] * small_unit_cost
    raw_large_cost = df["large_tokens"] * large_unit_cost
    norm_factor = raw_large_cost.mean()

    df["small_cost_norm"] = raw_small_cost / norm_factor
    df["large_cost_norm"] = raw_large_cost / norm_factor

    train_df, test_df = stratified_split(df, test_ratio=test_ratio, seed=seed)
    n_test = len(test_df)

    pre_router = CompactPreGenRouter(max_features=120, lr=0.3, epochs=600, l2=0.05, seed=seed)
    pre_router.fit(train_df["raw_query"].tolist(), train_df["oracle_escalate"].to_numpy())
    pre_probs = pre_router.predict_proba(test_df["raw_query"].tolist())
    pre_auc = compute_roc_auc(test_df["oracle_escalate"].to_numpy(), pre_probs)

    post_router = PostGenCascadeVerifier(lr=0.4, epochs=800, l2=0.02, seed=seed)
    post_router.fit(train_df)
    post_probs = post_router.predict_proba(test_df)
    post_auc = compute_roc_auc(test_df["oracle_escalate"].to_numpy(), post_probs)

    os.makedirs("models", exist_ok=True)
    with open("models/router_pipeline.pkl", "wb") as f:
        pickle.dump({"pre_router": pre_router, "post_router": post_router}, f)

    print(f"Train Set: N={len(train_df)} | Holdout Test Set: N={n_test}")
    print(f"Architecture A (Pre-Generation Router)  ROC-AUC: {pre_auc:.4f}")
    print(f"Architecture B (Post-Generation Cascade) ROC-AUC: {post_auc:.4f}")

    thresholds = [round(x * 0.05, 2) for x in range(21)]
    small_acc_arr = test_df["small_pass"].to_numpy()
    large_acc_arr = test_df["large_pass"].to_numpy()
    small_cost_arr = test_df["small_cost_norm"].to_numpy()
    large_cost_arr = test_df["large_cost_norm"].to_numpy()

    pre_results, post_results = [], []
    for tau in thresholds:
        m_pre = pre_probs >= tau
        s_pre = compute_bootstrap_ci(
            np.where(m_pre, large_acc_arr, small_acc_arr),
            np.where(m_pre, large_cost_arr, small_cost_arr),
            n_boot=n_boot, seed=seed
        )
        s_pre["threshold"] = tau
        s_pre["escalation_rate"] = float(m_pre.mean())
        pre_results.append(s_pre)

        m_post = post_probs >= tau
        post_cost = small_cost_arr + np.where(m_post, large_cost_arr, 0.0)
        s_post = compute_bootstrap_ci(
            np.where(m_post, large_acc_arr, small_acc_arr),
            post_cost,
            n_boot=n_boot, seed=seed
        )
        s_post["threshold"] = tau
        s_post["escalation_rate"] = float(m_post.mean())
        post_results.append(s_post)

    rng = np.random.default_rng(seed)
    rand_u = rng.random(n_test)
    rand_costs, rand_accs = [], []
    for rate in [0.0, 0.25, 0.50, 0.75, 1.0]:
        rmask = rand_u < rate
        rand_accs.append(np.where(rmask, large_acc_arr, small_acc_arr).mean() * 100)
        rand_costs.append(np.where(rmask, large_cost_arr, small_cost_arr).mean())

    pre_df = pd.DataFrame(pre_results)
    post_df = pd.DataFrame(post_results)
    pre_df.to_csv("results/tradeoff_pre_gen.csv", index=False)
    post_df.to_csv("results/tradeoff_post_gen.csv", index=False)

    print(f"\n=== POST-GENERATION CASCADE TRADE-OFF TABLE (HOLDOUT TEST SET, N={n_test}) ===")
    display_cols = ["threshold", "escalation_rate", "acc_mean", "cost_mean"]
    print(post_df[display_cols].to_string(index=False, formatters={
        "threshold": "{:.2f}".format,
        "escalation_rate": "{:.1%}".format,
        "acc_mean": "{:.2%}".format,
        "cost_mean": "{:.3f}x".format
    }))

    plt.figure(figsize=(10, 6.5))
    plt.plot(rand_costs, rand_accs, "--", color="#7f7f7f", alpha=0.8, label="Baseline: Random Routing")

    plt.plot(
        pre_df["cost_mean"], pre_df["acc_mean"] * 100,
        "-s", color="#ff7f0e", alpha=0.85, markersize=4,
        label=f"Pre-Gen Router (AUC={pre_auc:.2f}, No Small-Model Overhead)"
    )

    plt.errorbar(
        post_df["cost_mean"], post_df["acc_mean"] * 100,
        xerr=[post_df["cost_mean"] - post_df["cost_ci_low"], post_df["cost_ci_high"] - post_df["cost_mean"]],
        yerr=[(post_df["acc_mean"] - post_df["acc_ci_low"]) * 100, (post_df["acc_ci_high"] - post_df["acc_mean"]) * 100],
        fmt="-o", color="#1f77b4", ecolor="#aec7e8", elinewidth=2, capsize=4, markersize=5,
        label=f"Post-Gen Cascade (AUC={post_auc:.2f}, 95% Bootstrap CI)"
    )

    small_row = pre_df[pre_df["threshold"] == 1.0].iloc[0]
    large_row = pre_df[pre_df["threshold"] == 0.0].iloc[0]
    plt.scatter([small_row["cost_mean"]], [small_row["acc_mean"] * 100], color="#d62728", s=130, zorder=6, label="100% Small Model (allam-2-7b)")
    plt.scatter([large_row["cost_mean"]], [large_row["acc_mean"] * 100], color="#2ca02c", s=130, zorder=6, label="100% Large Model (gpt-oss-120b)")

    plt.title(f"Cost vs. Accuracy Pareto Frontier (Real LLMs, Holdout N={n_test})", fontsize=13, fontweight="bold")
    plt.xlabel("Relative Inference Compute Cost (1.0x = Always Large Model)", fontsize=11)
    plt.ylabel("Task Accuracy (%) on Holdout Test Set", fontsize=11)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig("results/pareto_frontier.png", dpi=300)
    print("\nSaved comparative Pareto chart -> results/pareto_frontier.png")


if __name__ == "__main__":
    main()
