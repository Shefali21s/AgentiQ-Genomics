
# generate_graphs.py

from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# --------------------------------------------------
# FILE CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

INPUT_PATH = BASE_DIR / "final_evaluation_metrics.csv"

OUTPUT_DIR = BASE_DIR / "graphs"

OUTPUT_DIR.mkdir(exist_ok=True)


# --------------------------------------------------
# LOAD ACTUAL BENCHMARK RESULTS
# --------------------------------------------------

df = pd.read_csv(INPUT_PATH)

df = df.set_index("Metric")

df["Gemini"] = pd.to_numeric(
    df["Gemini"], errors="coerce"
)

df["FSM"] = pd.to_numeric(
    df["FSM"], errors="coerce"
)


# --------------------------------------------------
# GRAPH CONFIGURATION
# --------------------------------------------------

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.dpi": 150
})

GEMINI_COLOR = "#4472C4"
FSM_COLOR = "#ED7D31"


# --------------------------------------------------
# REUSABLE GRAPH FUNCTION
# --------------------------------------------------

def comparison_graph(
    metrics,
    labels,
    title,
    ylabel,
    filename,
    decimals=2,
    logarithmic=False,
    upper_limit=None
):

    selected = df.loc[metrics]

    x = np.arange(len(metrics))

    width = 0.32

    fig, ax = plt.subplots(figsize=(9, 5))

    gemini_bars = ax.bar(
        x - width / 2,
        selected["Gemini"],
        width,
        label="Gemini + RAG",
        color=GEMINI_COLOR
    )

    fsm_bars = ax.bar(
        x + width / 2,
        selected["FSM"],
        width,
        label="FSM Baseline",
        color=FSM_COLOR
    )

    ax.set_title(title, fontweight="bold")

    ax.set_ylabel(ylabel)

    ax.set_xticks(x)

    ax.set_xticklabels(labels)

    ax.legend()

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.3
    )

    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)

    ax.spines["right"].set_visible(False)

    if logarithmic:
        ax.set_yscale("log")

    if upper_limit is not None:
        ax.set_ylim(0, upper_limit)

    ax.bar_label(
        gemini_bars,
        fmt=f"%.{decimals}f",
        padding=4,
        fontsize=10
    )

    ax.bar_label(
        fsm_bars,
        fmt=f"%.{decimals}f",
        padding=4,
        fontsize=10
    )

    ax.margins(y=0.15)

    fig.tight_layout()

    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Generated:", filename)


# --------------------------------------------------
# GRAPH 1: ACCURACY AND RELIABILITY
# --------------------------------------------------

comparison_graph(

    metrics=[
        "Task Success Rate (%)",
        "Valid Action Rate (%)",
        "Execution Error Rate (%)",
        "Explanation Correctness (%)"
    ],

    labels=[
        "TSR",
        "VAR",
        "EER",
        "EC"
    ],

    title="Accuracy and Reliability Comparison",

    ylabel="Percentage (%)",

    filename="accuracy_comparison.png",

    decimals=1,

    upper_limit=120
)


# --------------------------------------------------
# GRAPH 2: RESPONSE LATENCY
# --------------------------------------------------

comparison_graph(

    metrics=[
        "Mean Response Latency (s)",
        "Median Response Latency (s)"
    ],

    labels=[
        "Mean Latency",
        "Median Latency"
    ],

    title="Response Latency Comparison (Log Scale)",

    ylabel="Response Time (seconds)",

    filename="latency_comparison.png",

    decimals=6,

    logarithmic=True
)


# --------------------------------------------------
# GRAPH 3: USER INTERACTION TURNS
# --------------------------------------------------

comparison_graph(

    metrics=[
        "Mean Interaction Turns"
    ],

    labels=[
        "Interaction Turns"
    ],

    title="User Interaction Comparison",

    ylabel="Mean Number of User Inputs",

    filename="interaction_comparison.png",

    decimals=1,

    upper_limit=3
)


# --------------------------------------------------
# GRAPH 4: AUTOMATIC QUERY RETRIES
# --------------------------------------------------

comparison_graph(

    metrics=[
        "Mean Retry Count"
    ],

    labels=[
        "Automatic Query Retries"
    ],

    title="Automatic Query Retry Comparison",

    ylabel="Mean Retry Count",

    filename="retry_comparison.png",

    decimals=1,

    upper_limit=1
)


print("\nAll comparison graphs generated successfully.")

print("Graphs saved in:", OUTPUT_DIR)
