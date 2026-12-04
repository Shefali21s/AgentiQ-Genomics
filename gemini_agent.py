
import os
import json
import time
import pandas as pd

from dotenv import load_dotenv
from google import genai
from google.genai import types

import query_engine as qe
from rag_retriever import RAGRetriever


# --------------------------------------------------
# API CONFIGURATION
# --------------------------------------------------

load_dotenv()

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

MODEL_NAME = "gemini-3.5-flash-lite"


# --------------------------------------------------
# GEMINI TOOL DECLARATION
# --------------------------------------------------

filter_mutations_tool = {
    "name": "filter_mutations",
    "description": (
        "Filter TCGA mutations by chromosome "
        "and mutation classification."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "chromosome": {
                "type": "string",
                "description": "Chromosome such as chr7"
            },
            "variant_classification": {
                "type": "string",
                "description": (
                    "Exact mutation class such as "
                    "Missense_Mutation"
                )
            },
            "assembly": {
                "type": "string",
                "description": (
                    "Genome assembly such as GRCh38"
                )
            }
        },
        "required": ["chromosome"]
    }
}


tool = types.Tool(
    function_declarations=[filter_mutations_tool]
)


tool_config = types.ToolConfig(
    function_calling_config=types.FunctionCallingConfig(
        mode="ANY"
    )
)


config = types.GenerateContentConfig(
    tools=[tool],
    tool_config=tool_config,
    temperature=0
)


# --------------------------------------------------
# VALID ACTION CHECK
# --------------------------------------------------

def is_valid_action(function_call):

    if function_call.name != "filter_mutations":
        return False

    arguments = dict(function_call.args or {})

    allowed_keys = {
        "chromosome",
        "variant_classification",
        "assembly"
    }

    if not set(arguments).issubset(allowed_keys):
        return False

    chromosome = arguments.get("chromosome")

    variant = arguments.get(
        "variant_classification"
    )

    assembly = arguments.get("assembly")

    if not isinstance(chromosome, str):
        return False

    if chromosome not in qe.KNOWN_CHROMOSOMES:
        return False

    if variant is not None:

        if not isinstance(variant, str):
            return False

        if variant not in qe.KNOWN_VARIANT_TYPES:
            return False

    if assembly is not None:

        if not isinstance(assembly, str):
            return False

        if assembly != qe.KNOWN_ASSEMBLY:
            return False

    return True


# --------------------------------------------------
# RESULT EXPLANATION
# --------------------------------------------------

def generate_explanation(result):

    status = result.get("status")

    if status in ("ok", "empty"):

        mutations = result.get("n_mutations", 0)

        samples = result.get("n_samples", 0)

        return (
            f"Found {mutations} mutation records "
            f"across {samples} distinct samples."
        )

    return None


# --------------------------------------------------
# EXPLANATION VALIDATION
# --------------------------------------------------

def validate_explanation(explanation, result):

    if explanation is None:
        return None

    data = result.get("data")

    if not isinstance(data, pd.DataFrame):
        return None

    actual_mutations = len(data)

    actual_samples = data[
        "Tumor_Sample_Barcode"
    ].nunique()

    expected_explanation = (
        f"Found {actual_mutations} mutation records "
        f"across {actual_samples} distinct samples."
    )

    return explanation == expected_explanation


# --------------------------------------------------
# GEMINI AGENT
# --------------------------------------------------

def run_agent_query(question):

    start = time.perf_counter()

    proposed_actions = 0

    valid_actions = 0

    execution_attempts = 0

    execution_errors = 0

    interaction_turns = 1

    # The original agent does not perform
    # automatic genomic query correction.

    query_retries = 0

    arguments = {}

    explanation = None

    explanation_correct = None

    # ----------------------------------------------
    # RAG RETRIEVAL
    # ----------------------------------------------

    retriever = RAGRetriever()

    passages = retriever.retrieve(question)

    context = "\n\n".join(
        f"{p['source']}: {p['text']}"
        for p in passages
    )

    # Original notebook prompt

    prompt = f"""
Use the filter_mutations tool for this request.

Verified context:
{context}

User request:
{question}
"""

    # ----------------------------------------------
    # GEMINI FUNCTION CALLING
    # ----------------------------------------------

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=config
    )

    candidates = response.candidates or []

    function_calls = []

    if candidates:

        content = candidates[0].content

        if content:

            function_calls = [
                part.function_call
                for part in (content.parts or [])
                if getattr(
                    part,
                    "function_call",
                    None
                )
            ]

    proposed_actions = len(function_calls)

    valid_actions = sum(
        is_valid_action(call)
        for call in function_calls
    )

    # ----------------------------------------------
    # NO FUNCTION CALL
    # ----------------------------------------------

    if not function_calls:

        return {
            "question": question,
            "arguments": {},
            "status": "no_function_call",
            "n_mutations": None,
            "n_samples": None,

            "proposed_actions": proposed_actions,
            "valid_actions": valid_actions,
            "execution_attempts": execution_attempts,
            "execution_errors": execution_errors,
            "interaction_turns": interaction_turns,
            "query_retries": query_retries,

            "explanation": None,
            "explanation_correct": None,

            "latency_seconds": round(
                time.perf_counter() - start,
                3
            )
        }

    # Preserve original first-call execution.

    function_call = function_calls[0]

    arguments = dict(function_call.args or {})

    # ----------------------------------------------
    # VALIDATE BEFORE EXECUTION
    # ----------------------------------------------

    if not is_valid_action(function_call):

        return {
            "question": question,
            "arguments": arguments,
            "status": "invalid",
            "n_mutations": None,
            "n_samples": None,

            "proposed_actions": proposed_actions,
            "valid_actions": valid_actions,
            "execution_attempts": execution_attempts,
            "execution_errors": execution_errors,
            "interaction_turns": interaction_turns,
            "query_retries": query_retries,

            "explanation": None,
            "explanation_correct": None,

            "error": "Invalid function-call parameters.",

            "latency_seconds": round(
                time.perf_counter() - start,
                3
            )
        }

    # ----------------------------------------------
    # EXECUTE GENOMIC QUERY
    # ----------------------------------------------

    execution_attempts += 1

    try:

        result = qe.execute_query(**arguments)

        status = result["status"]

        if status in (
            "error",
            "failure",
            "execution_error",
            "backend_error"
        ):
            execution_errors += 1

    except Exception as error:

        execution_errors += 1

        result = {
            "status": "error",
            "n_mutations": None,
            "n_samples": None,
            "error": str(error)
        }

    # ----------------------------------------------
    # EXPLANATION AND VALIDATION
    # ----------------------------------------------

    explanation = generate_explanation(result)

    explanation_correct = validate_explanation(
        explanation,
        result
    )

    # ----------------------------------------------
    # FINAL OUTPUT
    # ----------------------------------------------

    output = {
        "question": question,
        "arguments": arguments,
        "status": result["status"],

        "n_mutations": result.get(
            "n_mutations",
            0
        ),

        "n_samples": result.get(
            "n_samples",
            0
        ),

        "latency_seconds": round(
            time.perf_counter() - start,
            3
        ),

        "proposed_actions": proposed_actions,

        "valid_actions": valid_actions,

        "execution_attempts": execution_attempts,

        "execution_errors": execution_errors,

        "interaction_turns": interaction_turns,

        "query_retries": query_retries,

        "explanation": explanation,

        "explanation_correct": explanation_correct,

        "error": result.get("error", "")
    }

    return output


# --------------------------------------------------
# ORIGINAL INDEPENDENT AGENT TEST
# --------------------------------------------------

if __name__ == "__main__":

    questions = [
        "Show missense mutations on chromosome 7",
        "Find nonsense mutations on chromosome 7",
        "Show all mutations on chromosome 1",
        "Show silent mutations on chromosome 12"
    ]

    results = []

    for question in questions:

        result = run_agent_query(question)

        results.append(result)

        print(result)

    benchmark_df = pd.DataFrame(results)

    print(benchmark_df.to_string(index=False))

    benchmark_df.to_csv(
        "gemini_function_call_benchmark.csv",
        index=False
    )

    print("Benchmark saved successfully.")
