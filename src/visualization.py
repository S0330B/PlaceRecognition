
import os
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

RESULT_DIR = "results"

SUMMARY_PATH = os.path.join(
    RESULT_DIR,
    "evaluation_summary.csv"
)

os.makedirs(RESULT_DIR, exist_ok=True)


# ============================================================
# LOAD EXPERIMENTAL RESULTS
# ============================================================

def load_results():

    if not os.path.exists(SUMMARY_PATH):
        raise FileNotFoundError(
            f"Evaluation results not found: {SUMMARY_PATH}\n"
            "Run evaluation.py first."
        )

    df = pd.read_csv(SUMMARY_PATH)

    required_columns = [
        "experiment",
        "recall_at_1",
        "recall_at_5",
        "average_retrieval_time_ms"
    ]

    for column in required_columns:
        if column not in df.columns:
            raise ValueError(
                f"Missing required column: {column}"
            )

    print("Experimental results loaded successfully!")
    print(df.to_string(index=False))

    return df


# ============================================================
# 1. RECALL COMPARISON
# ============================================================

def plot_recall(df):

    experiments = df["experiment"]

    recall_1 = df["recall_at_1"]
    recall_5 = df["recall_at_5"]

    x = range(len(experiments))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 6))

    bars1 = ax.bar(
        [i - width / 2 for i in x],
        recall_1,
        width,
        label="Recall@1"
    )

    bars2 = ax.bar(
        [i + width / 2 for i in x],
        recall_5,
        width,
        label="Recall@5"
    )

    ax.set_title(
        "Place Recognition: Recall Comparison",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("Experiment")
    ax.set_ylabel("Recall (%)")

    ax.set_xticks(list(x))
    ax.set_xticklabels(
        experiments,
        rotation=10,
        ha="right"
    )

    ax.set_ylim(0, 110)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    ax.bar_label(bars1, fmt="%.1f%%", padding=3)
    ax.bar_label(bars2, fmt="%.1f%%", padding=3)

    plt.tight_layout()

    output_path = os.path.join(
        RESULT_DIR,
        "recall_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print("\nSaved:", output_path)

    plt.show()
    plt.close()


# ============================================================
# 2. RETRIEVAL TIME COMPARISON
# ============================================================

def plot_retrieval_time(df):

    experiments = df["experiment"]

    times = df["average_retrieval_time_ms"]

    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(
        experiments,
        times,
        width=0.5
    )

    ax.set_title(
        "Average Retrieval Time per Query",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("Experiment")
    ax.set_ylabel("Retrieval Time (ms)")

    ax.grid(axis="y", linestyle="--", alpha=0.4)

    ax.bar_label(
        bars,
        fmt="%.4f ms",
        padding=4
    )

    plt.tight_layout()

    output_path = os.path.join(
        RESULT_DIR,
        "retrieval_time_comparison.png"
    )

    plt.savefig(
        output_path,
        dpi=300,
        bbox_inches="tight"
    )

    print("Saved:", output_path)

    plt.show()
    plt.close()


# ============================================================
# 3. PERFORMANCE SUMMARY
# ============================================================

def save_performance_summary(df):

    summary = df[
        [
            "experiment",
            "total_queries",
            "recall_at_1",
            "recall_at_5",
            "average_retrieval_time_ms"
        ]
    ].copy()

    summary["recall_at_1"] = (
        summary["recall_at_1"].map(
            lambda value: f"{value:.2f}%"
        )
    )

    summary["recall_at_5"] = (
        summary["recall_at_5"].map(
            lambda value: f"{value:.2f}%"
        )
    )

    summary["average_retrieval_time_ms"] = (
        summary["average_retrieval_time_ms"].map(
            lambda value: f"{value:.4f} ms"
        )
    )

    output_path = os.path.join(
        RESULT_DIR,
        "performance_summary.csv"
    )

    summary.to_csv(
        output_path,
        index=False
    )

    print("\nPerformance summary saved:", output_path)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 60)
    print("PLACE RECOGNITION VISUALIZATION")
    print("=" * 60)

    df = load_results()

    print("\nGenerating Recall comparison...")
    plot_recall(df)

    print("\nGenerating retrieval-time comparison...")
    plot_retrieval_time(df)

    print("\nSaving performance summary...")
    save_performance_summary(df)

    print("\nAll visualizations generated successfully!")


if __name__ == "__main__":
    main()
