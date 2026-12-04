
# evaluation_metrics.py

from pathlib import Path
import pandas as pd


# --------------------------------------------------
# FILE CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

INPUT_PATH = BASE_DIR / "20_query_comparison.csv"

OUTPUT_PATH = BASE_DIR / "final_evaluation_metrics.csv"


# --------------------------------------------------
# LOAD BENCHMARK RESULTS
# --------------------------------------------------

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        "Run benchmark.py first."
    )

df = pd.read_csv(INPUT_PATH)

if df.empty:
    raise ValueError("Benchmark results are empty.")

if "benchmark_version" not in df.columns:
    raise ValueError(
        "Old benchmark detected. "
        "Run the updated benchmark.py first."
    )

if not df["benchmark_version"].eq(2).all():
    raise ValueError("Incompatible benchmark version.")

if len(df) != 20 or df["task_id"].nunique() != 20:
    raise ValueError(
        "Benchmark incomplete. Complete all 20 tasks."
    )


# --------------------------------------------------
# HELPER FUNCTIONS
# --------------------------------------------------

def numeric(column):

    return pd.to_numeric(
        df[column],
        errors="coerce"
    )


def boolean(column):

    return (
        df[column]
        .astype(str)
        .str.strip()
        .str.lower()
        .map({
            "true": 1,
            "false": 0,
            "1": 1,
            "0": 0,
            "1.0": 1,
            "0.0": 0
        })
    )


def safe_percentage(numerator, denominator):

    if denominator == 0:
        return "N/A"

    return round(
        numerator / denominator * 100,
        2
    )


def mean_value(values):

    values = values.dropna()

    if values.empty:
        return "N/A"

    return round(values.mean(), 6)


def median_value(values):

    values = values.dropna()

    if values.empty:
        return "N/A"

    return round(values.median(), 6)


# --------------------------------------------------
# 1. TASK SUCCESS RATE
# --------------------------------------------------

def task_success_rate(agent):

    values = boolean(
        f"{agent}_task_success"
    )

    if values.isna().any():
        return "N/A"

    return safe_percentage(
        values.sum(),
        len(df)
    )


# --------------------------------------------------
# 2. VALID ACTION RATE
# --------------------------------------------------

def valid_action_rate(agent):

    valid = numeric(
        f"{agent}_valid_actions"
    )

    proposed = numeric(
        f"{agent}_proposed_actions"
    )

    available = (
        valid.notna()
        & proposed.notna()
    )

    return safe_percentage(
        valid[available].sum(),
        proposed[available].sum()
    )


# --------------------------------------------------
# 3. EXECUTION ERROR RATE
# --------------------------------------------------

def execution_error_rate(agent):

    errors = numeric(
        f"{agent}_execution_errors"
    )

    attempts = numeric(
        f"{agent}_execution_attempts"
    )

    available = (
        errors.notna()
        & attempts.notna()
    )

    return safe_percentage(
        errors[available].sum(),
        attempts[available].sum()
    )


# --------------------------------------------------
# 4. MEAN RESPONSE LATENCY
# --------------------------------------------------

def mean_latency(agent):

    return mean_value(
        numeric(f"{agent}_latency")
    )


# --------------------------------------------------
# 5. MEDIAN RESPONSE LATENCY
# --------------------------------------------------

def median_latency(agent):

    return median_value(
        numeric(f"{agent}_latency")
    )


# --------------------------------------------------
# 6. MEAN INTERACTION TURNS
# --------------------------------------------------

def mean_interaction_turns(agent):

    return mean_value(
        numeric(
            f"{agent}_interaction_turns"
        )
    )


# --------------------------------------------------
# 7. MEAN RETRY COUNT
# --------------------------------------------------

def mean_retry_count(agent):

    return mean_value(
        numeric(
            f"{agent}_query_retries"
        )
    )


# --------------------------------------------------
# 8. EXPLANATION CORRECTNESS
# --------------------------------------------------

def explanation_correctness(agent):

    values = boolean(
        f"{agent}_explanation_correct"
    ).dropna()

    return safe_percentage(
        values.sum(),
        len(values)
    )


# --------------------------------------------------
# ALL EIGHT SRS METRICS
# --------------------------------------------------

metric_functions = [

    (
        "Task Success Rate (%)",
        task_success_rate
    ),

    (
        "Valid Action Rate (%)",
        valid_action_rate
    ),

    (
        "Execution Error Rate (%)",
        execution_error_rate
    ),

    (
        "Mean Response Latency (s)",
        mean_latency
    ),

    (
        "Median Response Latency (s)",
        median_latency
    ),

    (
        "Mean Interaction Turns",
        mean_interaction_turns
    ),

    (
        "Mean Retry Count",
        mean_retry_count
    ),

    (
        "Explanation Correctness (%)",
        explanation_correctness
    )

]


metrics = []

for metric_name, function in metric_functions:

    metrics.append({

        "Metric": metric_name,

        "Gemini": function("gemini"),

        "FSM": function("fsm")

    })


metrics_df = pd.DataFrame(metrics)


# --------------------------------------------------
# ADDITIONAL COMPARISON METRICS
# --------------------------------------------------

mutation_agreement = boolean(
    "mutation_match"
).dropna()

sample_agreement = boolean(
    "sample_match"
).dropna()

gemini_api_retries = numeric(
    "gemini_api_retries"
)


# --------------------------------------------------
# DISPLAY FINAL RESULTS
# --------------------------------------------------

print("=" * 75)

print("AGENTIQ-GENOMICS: FINAL EVALUATION")

print("=" * 75)

print("\nTotal benchmark tasks:", len(df))

print("\nEIGHT SRS EVALUATION METRICS\n")

print(metrics_df.to_string(index=False))


print("\nADDITIONAL COMPARISON METRICS")

print(
    "Mutation Agreement (%):",
    safe_percentage(
        mutation_agreement.sum(),
        len(mutation_agreement)
    )
)

print(
    "Sample Agreement (%):",
    safe_percentage(
        sample_agreement.sum(),
        len(sample_agreement)
    )
)

print(
    "Mean Gemini API Retries:",
    mean_value(gemini_api_retries)
)

print(
    "Total Gemini API Retries:",
    gemini_api_retries.sum(min_count=1)
)


# --------------------------------------------------
# REPORT METRIC COVERAGE
# --------------------------------------------------

print("\nMETRIC COVERAGE")

for agent in ["gemini", "fsm"]:

    print(f"\n{agent.upper()}")

    for field in [
        "task_success",
        "proposed_actions",
        "valid_actions",
        "execution_attempts",
        "execution_errors",
        "latency",
        "interaction_turns",
        "query_retries",
        "explanation_correct"
    ]:

        column = f"{agent}_{field}"

        available = df[column].notna().sum()

        print(
            f"{field}: "
            f"{available}/{len(df)} tasks recorded"
        )


# --------------------------------------------------
# SAVE FINAL METRICS
# --------------------------------------------------

metrics_df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("\nFinal evaluation metrics saved.")

print("Output file:", OUTPUT_PATH)

print(
    "\nNote: N/A means insufficient data "
    "or an undefined denominator."
)

print(
    "Explanation correctness measures "
    "numerical consistency, not biological reasoning."
)

