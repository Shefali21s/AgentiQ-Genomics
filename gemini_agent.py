
import os
import json
import time
import pandas as pd

from dotenv import load_dotenv
from google import genai
from google.genai import types

import query_engine as qe
from rag_retriever import RAGRetriever

# API configuration for VS Code
load_dotenv()

client = genai.Client(
    api_key=os.environ["GEMINI_API_KEY"]
)

# Use the model name from the notebook
MODEL_NAME = "gemini-3.5-flash-lite"


# Define the Gemini tool
filter_mutations_tool = {
    "name": "filter_mutations",
    "description": "Filter TCGA mutations by chromosome and mutation classification.",
    "parameters": {
        "type": "object",
        "properties": {
            "chromosome": {
                "type": "string",
                "description": "Chromosome such as chr7"
            },
            "variant_classification": {
                "type": "string",
                "description": "Exact mutation class such as Missense_Mutation"
            },
            "assembly": {
                "type": "string",
                "description": "Genome assembly such as GRCh38"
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


def run_agent_query(question):

    start = time.perf_counter()

    retriever = RAGRetriever()
    passages = retriever.retrieve(question)

    context = "\n\n".join(
        f"{p['source']}: {p['text']}"
        for p in passages
    )

    prompt = f"""
Use the filter_mutations tool for this request.

Verified context:
{context}

User request:
{question}
"""

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=config
    )

    candidate = response.candidates[0]

    function_call = next(
        (
            part.function_call
            for part in candidate.content.parts
            if getattr(part, "function_call", None)
        ),
        None
    )

    if function_call is None:
        return {
            "question": question,
            "status": "no_function_call",
            "latency_seconds": round(
                time.perf_counter() - start, 3
            )
        }

    arguments = dict(function_call.args or {})

    result = qe.execute_query(**arguments)

    output = {
        "question": question,
        "arguments": arguments,
        "status": result["status"],
        "n_mutations": result.get("n_mutations", 0),
        "n_samples": result.get("n_samples", 0),
        "latency_seconds": round(
            time.perf_counter() - start, 3
        )
    }

    return output


# Test the agent independently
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
