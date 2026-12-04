
import os
import json
import time
import pandas as pd
import query_engine as qe

from fsm_baseline import FSMBaseline
from gemini_agent import run_agent_query


questions = [
    "Show missense mutations on chromosome 1",
    "Show missense mutations on chromosome 2",
    "Show missense mutations on chromosome 3",
    "Show missense mutations on chromosome 4",
    "Show missense mutations on chromosome 5",
    "Show missense mutations on chromosome 6",
    "Show missense mutations on chromosome 7",
    "Show missense mutations on chromosome 8",
    "Show missense mutations on chromosome 9",
    "Show missense mutations on chromosome 10",

    "Find nonsense mutations on chromosome 1",
    "Find nonsense mutations on chromosome 2",
    "Find nonsense mutations on chromosome 3",
    "Find nonsense mutations on chromosome 4",
    "Find nonsense mutations on chromosome 5",

    "Show silent mutations on chromosome 1",
    "Show silent mutations on chromosome 2",
    "Show silent mutations on chromosome 3",
    "Show silent mutations on chromosome 4",
    "Show silent mutations on chromosome 5"
]

output_path = "20_query_comparison.csv"

# Resume saved progress if available
if os.path.exists(output_path):
    results_df = pd.read_csv(output_path)
else:
    results_df = pd.DataFrame()

if "question" in results_df.columns:
    completed_questions = set(
        results_df["question"].astype(str)
    )
else:
    completed_questions = set()


def run_gemini_safely(question, attempts=3):

    for attempt in range(attempts):

        try:
            return run_agent_query(question)

        except Exception as error:

            if attempt == attempts - 1:
                return {
                    "status": "error",
                    "error": str(error),
                    "arguments": {},
                    "n_mutations": 0,
                    "n_samples": 0,
                    "latency_seconds": None
                }

            wait_time = 15 * (attempt + 1)

            print(
                f"Temporary Gemini error. "
                f"Retrying in {wait_time} seconds..."
            )

            time.sleep(wait_time)


for number, question in enumerate(questions, start=1):

    if question in completed_questions:
        print(f"Skipping completed query {number}/20")
        continue

    print(f"\nRunning query {number}/20:")
    print(question)

    gemini = run_gemini_safely(question)

    arguments = gemini.get("arguments", {}) or {}

    gemini_status = gemini.get(
        "status",
        "unknown"
    )

    gemini_mutations = gemini.get(
        "n_mutations",
        0
    )

    gemini_samples = gemini.get(
        "n_samples",
        0
    )

    gemini_latency = gemini.get(
        "latency_seconds"
    )

    # Extract Gemini parameters
    chromosome = arguments.get(
        "chromosome"
    )

    variant = arguments.get(
        "variant_classification"
    )

    assembly = arguments.get(
        "assembly"
    )

    # Default FSM values
    fsm_status = "unsupported"
    fsm_mutations = None
    fsm_samples = None
    fsm_latency = None

    # Run FSM using Gemini's extracted parameters
    if chromosome and variant:

        if assembly and assembly != qe.KNOWN_ASSEMBLY:

            fsm_status = "assembly_mismatch"

        else:

            start = time.perf_counter()

            fsm = FSMBaseline()

            fsm_data, fsm_status = fsm.run([
                chromosome,
                variant
            ])

            fsm_latency = round(
                time.perf_counter() - start,
                4
            )

            if fsm_data is None:
                fsm_mutations = 0
                fsm_samples = 0
            else:
                fsm_mutations = len(fsm_data)

                fsm_samples = (
                    fsm_data[
                        "Tumor_Sample_Barcode"
                    ].nunique()
                )

    # Compare Gemini and FSM
    mutation_match = None
    sample_match = None

    if (
        gemini_status in ["ok", "empty"]
        and fsm_status in ["ok", "empty_result"]
    ):

        mutation_match = (
            gemini_mutations == fsm_mutations
        )

        sample_match = (
            gemini_samples == fsm_samples
        )

    new_row = {
        "question": question,

        "gemini_arguments": json.dumps(
            arguments,
            sort_keys=True
        ),

        "gemini_status": gemini_status,
        "gemini_mutations": gemini_mutations,
        "gemini_samples": gemini_samples,
        "gemini_latency": gemini_latency,

        "fsm_status": fsm_status,
        "fsm_mutations": fsm_mutations,
        "fsm_samples": fsm_samples,
        "fsm_latency": fsm_latency,

        "mutation_match": mutation_match,
        "sample_match": sample_match,

        "error": gemini.get(
            "error",
            ""
        )
    }

    results_df = pd.concat(
        [
            results_df,
            pd.DataFrame([new_row])
        ],
        ignore_index=True
    )

    # Save after every query
    results_df.to_csv(
        output_path,
        index=False
    )

    print(
        f"Gemini status: {gemini_status}"
    )

    print(
        f"FSM status: {fsm_status}"
    )

    print(
        f"Mutation counts match: {mutation_match}"
    )

    time.sleep(1)


print("\n20-query benchmark completed or partially saved.")

print(results_df.to_string(index=False))

print("Saved to:", output_path)
