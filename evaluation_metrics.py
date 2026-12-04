
# evaluation_metrics.py

from pathlib import Path
import pandas as pd

# --------------------------------------------------
# LOAD BENCHMARK RESULTS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

input_path = BASE_DIR / "20_query_comparison.csv"

output_path = BASE_DIR / "final_evaluation_metrics.csv"

if not input_path.exists():
    raise FileNotFoundError(
        "Run benchmark.py before calculating metrics."
    )

results_df = pd.read_csv(input_path)

if results_df.empty:
    raise ValueError("Benchmark results are empty.")

# --------------------------------------------------
# TOTAL AND SUCCESSFUL QUERIES
# --------------------------------------------------

gemini_total = len(results_df)

gemini_success = (
    results_df["gemini_status"] == "ok"
).sum()

fsm_total = len(results_df)

fsm_success = (
    results_df["fsm_status"] == "ok"
).sum()

# --------------------------------------------------
# EVALUATION METRICS
# --------------------------------------------------

metrics = {
    "Gemini task success rate (%)":
        round(
            gemini_success / gemini_total * 100,
            2
        ),

    "Gemini execution error rate (%)":
        round(
            (gemini_total - gemini_success)
            / gemini_total * 100,
            2
        ),

    "FSM task success rate (%)":
        round(
            fsm_success / fsm_total * 100,
            2
        ),

    "Gemini-FSM mutation agreement (%)":
        round(
            results_df["mutation_match"].mean() * 100,
            2
        ),

    "Gemini-FSM sample agreement (%)":
        round(
            results_df["sample_match"].mean() * 100,
            2
        ),

    "Gemini average latency (seconds)":
        round(
            results_df["gemini_latency"].mean(),
            3
        ),

    "FSM average latency (seconds)":
        round(
            results_df["fsm_latency"].mean(),
            4
        )
}

# --------------------------------------------------
# CREATE METRICS TABLE
# --------------------------------------------------

metrics_df = pd.DataFrame(
    list(metrics.items()),
    columns=["Metric", "Value"]
)

# --------------------------------------------------
# DISPLAY RESULTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("AGENTIQ-GENOMICS: FINAL EVALUATION METRICS")
print("=" * 65)

print("\nTotal queries completed:", len(results_df))

print("Gemini successful queries:", gemini_success)

print("FSM successful queries:", fsm_success)

print(
    "Mutation-count matches:",
    results_df["mutation_match"].sum()
)

print(
    "Sample-count matches:",
    results_df["sample_match"].sum()
)

print("\nEVALUATION METRICS\n")

print(metrics_df.to_string(index=False))

# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

metrics_df.to_csv(
    output_path,
    index=False
)

print("\nFinal evaluation metrics saved.")

print("Saved to:", output_path)
