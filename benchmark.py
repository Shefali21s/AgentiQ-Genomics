
import json
import time
from pathlib import Path

import pandas as pd
import query_engine as qe

from fsm_baseline import FSMBaseline
from gemini_agent import run_agent_query


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent

output_path = BASE_DIR / "20_query_comparison.csv"

MAX_ATTEMPTS = 3

SUCCESS_STATUSES = {
    "ok",
    "empty",
    "empty_result"
}


# --------------------------------------------------
# ORIGINAL 20 BENCHMARK QUESTIONS
# --------------------------------------------------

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


# --------------------------------------------------
# INDEPENDENT REFERENCE PARAMETERS
# --------------------------------------------------

reference_parameters = (

    [
        (f"chr{i}", "Missense_Mutation")
        for i in range(1, 11)
    ]

    +

    [
        (f"chr{i}", "Nonsense_Mutation")
        for i in range(1, 6)
    ]

    +

    [
        (f"chr{i}", "Silent")
        for i in range(1, 6)
    ]
)

assert len(questions) == len(reference_parameters)


# --------------------------------------------------
# REFERENCE ANSWERS FROM DATASET
# --------------------------------------------------

def get_reference(chromosome, variant):

    data = qe.MUTATIONS

    filtered = data[
        (data["Chromosome"] == chromosome)
        &
        (data["Variant_Classification"] == variant)
    ]

    return {
        "n_mutations": len(filtered),

        "n_samples": filtered[
            "Tumor_Sample_Barcode"
        ].nunique()
    }


# --------------------------------------------------
# GEMINI EXECUTION WITH API RETRIES
# --------------------------------------------------

def run_gemini_safely(question, attempts=MAX_ATTEMPTS):

    start = time.perf_counter()

    api_retries = 0

    for attempt in range(attempts):

        try:

            result = run_agent_query(question)

            result["api_retries"] = api_retries

            result["latency_seconds"] = round(
                time.perf_counter() - start,
                6
            )

            return result

        except Exception as error:

            code = getattr(error, "code", None)

            retryable = code in (
                429, 500, 503, 504
            )

            if (
                not retryable
                or attempt == attempts - 1
            ):

                return {
                    "status": "error",
                    "error": str(error),
                    "arguments": {},
                    "n_mutations": None,
                    "n_samples": None,

                    "proposed_actions": None,
                    "valid_actions": None,
                    "execution_attempts": None,
                    "execution_errors": None,
                    "interaction_turns": 1,
                    "query_retries": None,

                    "explanation": None,
                    "explanation_correct": None,

                    "api_retries": api_retries,

                    "latency_seconds": round(
                        time.perf_counter() - start,
                        6
                    )
                }

            api_retries += 1

            wait_time = 15 * (attempt + 1)

            print(
                f"Temporary Gemini API error. "
                f"Retrying in {wait_time} seconds..."
            )

            time.sleep(wait_time)


# --------------------------------------------------
# INDEPENDENT FSM EXECUTION
# --------------------------------------------------

def run_fsm(chromosome, variant):

    fsm = FSMBaseline()

    start = time.perf_counter()

    data, status = fsm.run([
        chromosome,
        variant
    ])

    latency = round(
        time.perf_counter() - start,
        6
    )

    metrics = fsm.get_metrics()

    metrics["status"] = status

    metrics["latency_seconds"] = latency

    metrics["n_mutations"] = (
        len(data)
        if data is not None
        else None
    )

    metrics["n_samples"] = (
        data["Tumor_Sample_Barcode"].nunique()
        if data is not None
        else None
    )

    return metrics


# --------------------------------------------------
# CHECK PARAMETER CORRECTNESS
# --------------------------------------------------

def parameters_correct(arguments, chromosome, variant):

    if not isinstance(arguments, dict):
        return False

    allowed_keys = {
        "chromosome",
        "variant_classification",
        "assembly"
    }

    return (

        arguments.get("chromosome")
        == chromosome

        and

        arguments.get("variant_classification")
        == variant

        and

        arguments.get("assembly")
        in (None, qe.KNOWN_ASSEMBLY)

        and

        set(arguments).issubset(allowed_keys)

    )


# --------------------------------------------------
# CHECK RESULT CORRECTNESS
# --------------------------------------------------

def result_correct(result, reference):

    status = result.get("status")

    if reference["n_mutations"] == 0:

        expected_statuses = {
            "empty",
            "empty_result"
        }

    else:

        expected_statuses = {"ok"}

    return (

        status in expected_statuses

        and

        result.get("n_mutations")
        == reference["n_mutations"]

        and

        result.get("n_samples")
        == reference["n_samples"]

    )


# --------------------------------------------------
# BENCHMARK EXECUTION
# --------------------------------------------------

def main():

    # Start a fresh experiment because the previous
    # CSV does not contain the new evaluation fields.

    results = []

    print("=" * 70)

    print(
        "AGENTIQ-GENOMICS: "
        "FSM VS GEMINI BENCHMARK"
    )

    print("=" * 70)

    for number, (
        question,
        reference_input
    ) in enumerate(
        zip(questions, reference_parameters),
        start=1
    ):

        chromosome, variant = reference_input

        print(
            f"\nRunning query "
            f"{number}/{len(questions)}"
        )

        print(question)

        # ------------------------------------------
        # REFERENCE ANSWER
        # ------------------------------------------

        reference = get_reference(
            chromosome,
            variant
        )

        # ------------------------------------------
        # GEMINI
        # ------------------------------------------

        gemini = run_gemini_safely(question)

        arguments = gemini.get(
            "arguments",
            {}
        ) or {}

        gemini_status = gemini.get(
            "status",
            "unknown"
        )

        # ------------------------------------------
        # FSM
        # ------------------------------------------

        # IMPORTANT:
        # FSM inputs are independently specified.
        # They do not come from Gemini.

        fsm = run_fsm(
            chromosome,
            variant
        )

        fsm_status = fsm.get("status")

        # ------------------------------------------
        # TASK SUCCESS
        # ------------------------------------------

        gemini_parameters_correct = (
            parameters_correct(
                arguments,
                chromosome,
                variant
            )
        )

        gemini_task_success = (

            gemini_parameters_correct

            and

            result_correct(
                gemini,
                reference
            )

        )

        fsm_task_success = result_correct(
            fsm,
            reference
        )

        # ------------------------------------------
        # RESULT AGREEMENT
        # ------------------------------------------

        mutation_match = None

        sample_match = None

        if (
            gemini_status in SUCCESS_STATUSES
            and fsm_status in SUCCESS_STATUSES
        ):

            mutation_match = (
                gemini.get("n_mutations")
                == fsm.get("n_mutations")
            )

            sample_match = (
                gemini.get("n_samples")
                == fsm.get("n_samples")
            )

        # ------------------------------------------
        # SAVE BENCHMARK RECORD
        # ------------------------------------------

        new_row = {

            "benchmark_version": 2,

            "task_id": f"BQ{number:03d}",

            "question": question,

            "reference_chromosome":
                chromosome,

            "reference_variant":
                variant,

            "reference_mutations":
                reference["n_mutations"],

            "reference_samples":
                reference["n_samples"],

            # Gemini results

            "gemini_arguments":
                json.dumps(
                    arguments,
                    sort_keys=True
                ),

            "gemini_status":
                gemini_status,

            "gemini_mutations":
                gemini.get("n_mutations"),

            "gemini_samples":
                gemini.get("n_samples"),

            "gemini_latency":
                gemini.get("latency_seconds"),

            "gemini_parameters_correct":
                gemini_parameters_correct,

            "gemini_task_success":
                gemini_task_success,

            "gemini_proposed_actions":
                gemini.get("proposed_actions"),

            "gemini_valid_actions":
                gemini.get("valid_actions"),

            "gemini_execution_attempts":
                gemini.get("execution_attempts"),

            "gemini_execution_errors":
                gemini.get("execution_errors"),

            "gemini_interaction_turns":
                gemini.get("interaction_turns"),

            "gemini_query_retries":
                gemini.get("query_retries"),

            "gemini_api_retries":
                gemini.get("api_retries"),

            "gemini_explanation":
                gemini.get("explanation"),

            "gemini_explanation_correct":
                gemini.get("explanation_correct"),

            # FSM results

            "fsm_status":
                fsm_status,

            "fsm_mutations":
                fsm.get("n_mutations"),

            "fsm_samples":
                fsm.get("n_samples"),

            "fsm_latency":
                fsm.get("latency_seconds"),

            "fsm_task_success":
                fsm_task_success,

            "fsm_proposed_actions":
                fsm.get("proposed_actions"),

            "fsm_valid_actions":
                fsm.get("valid_actions"),

            "fsm_execution_attempts":
                fsm.get("execution_attempts"),

            "fsm_execution_errors":
                fsm.get("execution_errors"),

            "fsm_interaction_turns":
                fsm.get("interaction_turns"),

            "fsm_query_retries":
                fsm.get("query_retries"),

            "fsm_invalid_inputs":
                fsm.get("invalid_inputs"),

            "fsm_reprompts":
                fsm.get("reprompts"),

            "fsm_transition_count":
                fsm.get("transition_count"),

            "fsm_explanation":
                fsm.get("explanation"),

            "fsm_explanation_correct":
                fsm.get("explanation_correct"),

            # Comparison

            "mutation_match":
                mutation_match,

            "sample_match":
                sample_match,

            "error":
                gemini.get("error", ""),

            "fsm_error":
                fsm.get("error", "")

        }

        results.append(new_row)

        results_df = pd.DataFrame(results)

        # Save progress after every query.

        results_df.to_csv(
            output_path,
            index=False
        )

        # ------------------------------------------
        # DISPLAY RESULTS
        # ------------------------------------------

        print(
            "Reference mutations:",
            reference["n_mutations"]
        )

        print(
            "Reference samples:",
            reference["n_samples"]
        )

        print(
            "Gemini status:",
            gemini_status
        )

        print(
            "FSM status:",
            fsm_status
        )

        print(
            "Gemini task success:",
            gemini_task_success
        )

        print(
            "FSM task success:",
            fsm_task_success
        )

        print(
            "Mutation counts match:",
            mutation_match
        )

        print(
            "Sample counts match:",
            sample_match
        )

        print(
            "Gemini interaction turns:",
            gemini.get("interaction_turns")
        )

        print(
            "FSM interaction turns:",
            fsm.get("interaction_turns")
        )

        time.sleep(1)


    # ----------------------------------------------
    # FINAL SUMMARY
    # ----------------------------------------------

    results_df = pd.DataFrame(results)

    print("\n" + "=" * 70)

    print("BENCHMARK COMPLETED")

    print("=" * 70)

    print(
        "Total queries:",
        len(results_df)
    )

    print(
        "Gemini task success rate:",
        round(
            results_df[
                "gemini_task_success"
            ].mean() * 100,
            2
        ),
        "%"
    )

    print(
        "FSM task success rate:",
        round(
            results_df[
                "fsm_task_success"
            ].mean() * 100,
            2
        ),
        "%"
    )

    print(
        "Gemini mean latency:",
        results_df["gemini_latency"].mean()
    )

    print(
        "FSM mean latency:",
        results_df["fsm_latency"].mean()
    )

    print("\nSaved to:", output_path)


if __name__ == "__main__":

    main()
