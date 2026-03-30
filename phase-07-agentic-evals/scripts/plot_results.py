"""
Generate charts from sample results.
"""

from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
RESULTS_PATH = ROOT / "results" / "sample_runs" / "results.jsonl"
CHARTS_DIR = ROOT / "results" / "charts"


def load_results() -> pd.DataFrame:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(f"Results not found: {RESULTS_PATH}")

    df = pd.read_json(RESULTS_PATH, lines=True)
    metrics_df = pd.json_normalize(df["metrics"])
    df = pd.concat([df.drop(columns=["metrics"]), metrics_df], axis=1)
    return df


def chart_success_rate(df: pd.DataFrame) -> None:
    summary = df.groupby("agent_name")["overall_success"].mean().reset_index()
    plt.figure(figsize=(6, 4))
    sns.barplot(data=summary, x="agent_name", y="overall_success", color="#4C72B0")
    plt.ylim(0, 1)
    plt.title("Overall Success Rate")
    plt.ylabel("Success Rate")
    plt.xlabel("Agent")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "success_rate_by_agent.png")
    plt.close()


def chart_tool_precision_recall(df: pd.DataFrame) -> None:
    summary = df.groupby("agent_name")[["tool_precision", "tool_recall"]].mean().reset_index()
    summary = summary.melt(id_vars="agent_name", var_name="metric", value_name="value")

    plt.figure(figsize=(6, 4))
    sns.barplot(data=summary, x="agent_name", y="value", hue="metric", palette="Set2")
    plt.ylim(0, 1)
    plt.title("Tool Precision vs Recall")
    plt.ylabel("Score")
    plt.xlabel("Agent")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "tool_precision_recall.png")
    plt.close()


def chart_latency_cost(df: pd.DataFrame) -> None:
    summary = df.groupby("agent_name").agg(
        avg_latency_ms=("latency_ms", "mean"),
        avg_cost_usd=("cost_usd", "mean"),
        success_rate=("overall_success", "mean"),
    ).reset_index()

    plt.figure(figsize=(6, 4))
    sns.scatterplot(
        data=summary,
        x="avg_latency_ms",
        y="avg_cost_usd",
        size="success_rate",
        hue="agent_name",
        sizes=(50, 300),
        palette="Dark2",
    )
    plt.title("Latency vs Cost (Bubble = Success Rate)")
    plt.xlabel("Avg Latency (ms)")
    plt.ylabel("Avg Cost (USD)")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "latency_cost_scatter.png")
    plt.close()


def chart_category_success(df: pd.DataFrame) -> None:
    summary = df.groupby(["category", "agent_name"])["overall_success"].mean().reset_index()
    plt.figure(figsize=(8, 4))
    sns.barplot(data=summary, x="category", y="overall_success", hue="agent_name", palette="Set1")
    plt.ylim(0, 1)
    plt.title("Success Rate by Category")
    plt.ylabel("Success Rate")
    plt.xlabel("Category")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "category_success.png")
    plt.close()


def chart_failure_modes(df: pd.DataFrame) -> None:
    reasons = []
    for r in df["failure_reasons"].tolist():
        if isinstance(r, list):
            reasons.extend(r)

    if not reasons:
        return

    counts = pd.Series(reasons).value_counts().head(8)

    plt.figure(figsize=(8, 4))
    sns.barplot(x=counts.index, y=counts.values, color="#C44E52")
    plt.title("Top Failure Modes")
    plt.ylabel("Count")
    plt.xlabel("Failure Reason")
    plt.xticks(rotation=30, ha="right")
    plt.tight_layout()
    plt.savefig(CHARTS_DIR / "failure_modes.png")
    plt.close()


def main() -> None:
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_results()

    chart_success_rate(df)
    chart_tool_precision_recall(df)
    chart_latency_cost(df)
    chart_category_success(df)
    chart_failure_modes(df)

    print(f"Charts written to {CHARTS_DIR}")


if __name__ == "__main__":
    main()
