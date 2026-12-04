
import time
import pandas as pd
import query_engine as qe

from fsm_baseline import FSMBaseline
from gemini_agent import run_agent_query


# --------------------------------------------------
# USER INPUT
# --------------------------------------------------

custom_question = input(
    "Write your mutation query: "
).strip()


# --------------------------------------------------
# GEMINI AGENT
# --------------------------------------------------

gemini_result = run_agent_query(custom_question)

print("\n" + "=" * 60)
print("GEMINI + RAG RESULT")
print("=" * 60)

print("Question:", custom_question)
print("Arguments:", gemini_result.get("arguments"))
print("Status:", gemini_result.get("status"))
print("Mutations:", gemini_result.get("n_mutations", 0))
print("Samples:", gemini_result.get("n_samples", 0))
print("Latency:", gemini_result.get("latency_seconds"), "seconds")


# Extract parameters

arguments = gemini_result.get("arguments") or {}

chromosome = arguments.get("chromosome")
variant = arguments.get("variant_classification")
assembly = arguments.get("assembly")


# --------------------------------------------------
# FSM BASELINE
# --------------------------------------------------

print("\n" + "=" * 60)
print("FSM BASELINE RESULT")
print("=" * 60)

if chromosome is None or variant is None:

    print("FSM cannot run this exact query.")
    print("Both chromosome and variant are required.")

    fsm_status = "unsupported"
    fsm_mutations = None
    fsm_samples = None
    fsm_latency = None

elif assembly and assembly != qe.KNOWN_ASSEMBLY:

    print("Genome assembly does not match the dataset.")

    fsm_status = "assembly_mismatch"
    fsm_mutations = None
    fsm_samples = None
    fsm_latency = None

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

    fsm_mutations = (
        0 if fsm_data is None
        else len(fsm_data)
    )

    fsm_samples = (
        0 if fsm_data is None
        else fsm_data["Tumor_Sample_Barcode"].nunique()
    )

    print("Chromosome:", chromosome)
    print("Variant:", variant)
    print("Status:", fsm_status)
    print("Mutations:", fsm_mutations)
    print("Samples:", fsm_samples)
    print("Latency:", fsm_latency, "seconds")


# --------------------------------------------------
# COMPARISON
# --------------------------------------------------

print("\n" + "=" * 60)
print("FSM VS GEMINI COMPARISON")
print("=" * 60)

if (
    fsm_status == "ok"
    and gemini_result.get("status") == "ok"
):

    mutation_match = (
        gemini_result["n_mutations"] == fsm_mutations
    )

    sample_match = (
        gemini_result["n_samples"] == fsm_samples
    )

    print("Mutation counts match:", mutation_match)
    print("Sample counts match:", sample_match)

else:

    print(
        "Direct comparison unavailable because "
        "one system did not return an OK result."
    )


# --------------------------------------------------
# SAVE COMPARISON RESULTS
# --------------------------------------------------

custom_test = pd.DataFrame([{
    "question": custom_question,
    "gemini_status": gemini_result.get("status"),
    "gemini_mutations": gemini_result.get("n_mutations", 0),
    "gemini_samples": gemini_result.get("n_samples", 0),
    "gemini_latency": gemini_result.get("latency_seconds"),
    "fsm_status": fsm_status,
    "fsm_mutations": fsm_mutations,
    "fsm_samples": fsm_samples,
    "fsm_latency": fsm_latency
}])


print("\nCOMPARISON TABLE\n")

print(custom_test.to_string(index=False))


custom_test.to_csv(
    "custom_query_comparison.csv",
    index=False
)

print("\nCustom query comparison saved successfully.")

print("\n" + "=" * 60)
print("DEMONSTRATION COMPLETE")
print("=" * 60)
