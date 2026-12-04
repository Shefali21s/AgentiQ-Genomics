
# dashboard.py

from pathlib import Path
import json
import time
import pandas as pd
import gradio as gr

import query_engine as qe
from fsm_baseline import FSMBaseline
from gemini_agent import run_agent_query

try:
    from gmql_adapter import GMQLAdapter
except Exception:
    GMQLAdapter = None


# --------------------------------------------------
# LOAD BENCHMARK RESULTS
# --------------------------------------------------

benchmark_path = (
    Path(__file__).resolve().parent
    / "20_query_comparison.csv"
)

benchmark_table = (
    pd.read_csv(benchmark_path)
    if benchmark_path.exists()
    else pd.DataFrame()
)

columns_to_show = [
    "question",
    "gemini_status",
    "gemini_mutations",
    "gemini_samples",
    "gemini_latency",
    "fsm_status",
    "fsm_mutations",
    "fsm_samples",
    "fsm_latency",
    "mutation_match",
    "sample_match"
]

if len(benchmark_table) > 0:

    benchmark_view = benchmark_table[
        [
            column
            for column in columns_to_show
            if column in benchmark_table.columns
        ]
    ]

    metrics_view = pd.DataFrame({
        "Metric": [
            "Total queries",
            "Gemini success rate",
            "FSM success rate",
            "Mutation agreement",
            "Sample agreement",
            "Average Gemini latency",
            "Average FSM latency"
        ],
        "Value": [
            len(benchmark_table),

            f"{benchmark_table['gemini_status'].eq('ok').mean() * 100:.2f}%",

            f"{benchmark_table['fsm_status'].eq('ok').mean() * 100:.2f}%",

            f"{benchmark_table['mutation_match'].dropna().mean() * 100:.2f}%",

            f"{benchmark_table['sample_match'].dropna().mean() * 100:.2f}%",

            f"{pd.to_numeric(benchmark_table['gemini_latency'], errors='coerce').mean():.3f} seconds",

            f"{pd.to_numeric(benchmark_table['fsm_latency'], errors='coerce').mean():.4f} seconds"
        ]
    })

else:

    benchmark_view = pd.DataFrame({
        "Message": ["No benchmark results available"]
    })

    metrics_view = pd.DataFrame({
        "Metric": ["Benchmark"],
        "Value": ["Run the benchmark first"]
    })


# --------------------------------------------------
# CUSTOM QUERY COMPARISON
# --------------------------------------------------

def run_custom_comparison(question):

    empty_table = pd.DataFrame()

    if not question or not question.strip():
        return (
            "Please enter a query.",
            "",
            "",
            "",
            empty_table
        )

    try:
        gemini = run_agent_query(question)

    except Exception as error:
        return (
            "## Gemini Error\n\n"
            + str(error),
            "FSM was not executed.",
            "Comparison unavailable.",
            "GMQL query unavailable.",
            empty_table
        )

    arguments = gemini.get(
        "arguments",
        {}
    ) or {}

    if not isinstance(arguments, dict):
        arguments = {}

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

    gemini_markdown = "\n".join([
        "## Gemini Agent Result",
        "",
        "### Extracted Parameters",
        "",
        "```json",
        json.dumps(arguments, indent=2),
        "```",
        "",
        f"Status: `{gemini_status}`",
        "",
        f"Mutations: `{gemini_mutations}`",
        "",
        f"Samples: `{gemini_samples}`",
        "",
        f"Latency: `{gemini_latency} seconds`"
    ])

    # ----------------------------------------------
    # PREVIEW MATCHING RECORDS
    # ----------------------------------------------

    preview = pd.DataFrame()

    try:
        backend_result = qe.execute_query(**arguments)
        data = backend_result.get("data")

        if isinstance(data, pd.DataFrame):
            preview = data.head(10)

    except Exception:
        preview = pd.DataFrame()

    # ----------------------------------------------
    # EXTRACT PARAMETERS
    # ----------------------------------------------

    chromosome = arguments.get(
        "chromosome"
    )

    variant = arguments.get(
        "variant_classification"
    )

    assembly = arguments.get(
        "assembly"
    )

    fsm_status = "unsupported"
    fsm_mutations = None
    fsm_samples = None
    fsm_latency = None

    # ----------------------------------------------
    # FSM BASELINE
    # ----------------------------------------------

    if not chromosome or not variant:

        fsm_markdown = "\n".join([
            "## FSM Baseline",
            "",
            "The FSM requires both:",
            "",
            "1. Chromosome",
            "2. Variant classification"
        ])

    elif assembly and assembly != qe.KNOWN_ASSEMBLY:

        fsm_status = "assembly_mismatch"

        fsm_markdown = (
            "## FSM Baseline\n\n"
            f"The requested assembly `{assembly}` does not match "
            f"the dataset assembly `{qe.KNOWN_ASSEMBLY}`."
        )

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

        fsm_markdown = "\n".join([
            "## FSM Baseline Result",
            "",
            f"Inputs: `{chromosome}`, `{variant}`",
            "",
            f"Status: `{fsm_status}`",
            "",
            f"Mutations: `{fsm_mutations}`",
            "",
            f"Samples: `{fsm_samples}`",
            "",
            f"Latency: `{fsm_latency} seconds`"
        ])

    # ----------------------------------------------
    # COMPARE GEMINI AND FSM
    # ----------------------------------------------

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

        comparison_markdown = "\n".join([
            "## Comparison",
            "",
            f"Mutation counts match: **{mutation_match}**",
            "",
            f"Sample counts match: **{sample_match}**",
            "",
            f"Gemini latency: `{gemini_latency} seconds`",
            "",
            f"FSM latency: `{fsm_latency} seconds`"
        ])

    else:

        comparison_markdown = (
            "## Comparison\n\n"
            "This query cannot be compared directly because "
            "the FSM does not support this query type."
        )

    # ----------------------------------------------
    # GMQL QUERY GENERATION
    # ----------------------------------------------

    if GMQLAdapter is not None and chromosome:

        try:
            gmql = GMQLAdapter()

            gmql_query = gmql.build_filter_query(
                chromosome=chromosome,
                variant_classification=variant
            )

            gmql_markdown = "\n".join([
                "## Generated GMQL Query",
                "",
                "```text",
                gmql_query,
                "```",
                "",
                "Live GMQL execution is not configured."
            ])

        except Exception as error:

            gmql_markdown = (
                "## GMQL Error\n\n"
                + str(error)
            )

    else:

        gmql_markdown = (
            "## GMQL\n\n"
            "No GMQL query was generated."
        )

    return (
        gemini_markdown,
        fsm_markdown,
        comparison_markdown,
        gmql_markdown,
        preview
    )


# --------------------------------------------------
# GRADIO DASHBOARD
# --------------------------------------------------

with gr.Blocks(
    title="AgentiQ-Genomics Dashboard"
) as dashboard:

    gr.Markdown(
        "# AgentiQ-Genomics Dashboard\n"
        "## Gemini Agent versus FSM Baseline"
    )

    # ----------------------------------------------
    # TAB 1: DASHBOARD OVERVIEW
    # ----------------------------------------------

    with gr.Tab("Dashboard Overview"):

        gr.Markdown("## Final Metrics")

        gr.Dataframe(
            value=metrics_view,
            interactive=False
        )

        gr.Markdown("## 20-Query Benchmark")

        gr.Dataframe(
            value=benchmark_view,
            interactive=False
        )

    # ----------------------------------------------
    # TAB 2: CUSTOM QUERY
    # ----------------------------------------------

    with gr.Tab("Custom Query"):

        query_input = gr.Textbox(
            label="Enter your genomics query",
            placeholder=(
                "Example: Show missense mutations "
                "on chromosome 7"
            ),
            lines=2
        )

        run_button = gr.Button(
            "Run on Gemini and FSM",
            variant="primary"
        )

        with gr.Row():
            gemini_output = gr.Markdown()
            fsm_output = gr.Markdown()

        comparison_output = gr.Markdown()
        gmql_output = gr.Markdown()

        gr.Markdown("## First 10 Matching Records")

        mutation_table = gr.Dataframe(
            interactive=False
        )

        run_button.click(
            fn=run_custom_comparison,
            inputs=query_input,
            outputs=[
                gemini_output,
                fsm_output,
                comparison_output,
                gmql_output,
                mutation_table
            ]
        )


# --------------------------------------------------
# LAUNCH DASHBOARD
# --------------------------------------------------

if __name__ == "__main__":

    dashboard.launch(
        share=False,
        debug=True
    )
