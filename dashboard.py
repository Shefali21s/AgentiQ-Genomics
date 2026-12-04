
# dashboard.py
# AgentiQ-Genomics Final Dashboard

from pathlib import Path
import json
import time

import pandas as pd
import gradio as gr

import query_engine as qe

from fsm_baseline import FSMBaseline
from gemini_agent import run_agent_query
from gmql_adapter import GMQLAdapter


# ==================================================
# FILE CONFIGURATION
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

BENCHMARK_PATH = BASE_DIR / "20_query_comparison.csv"

EVALUATION_PATH = BASE_DIR / "final_evaluation_metrics.csv"

GRAPHS_DIR = BASE_DIR / "graphs"


# ==================================================
# LOAD BENCHMARK RESULTS
# ==================================================

benchmark_table = (

    pd.read_csv(BENCHMARK_PATH)

    if BENCHMARK_PATH.exists()

    else pd.DataFrame()

)


columns_to_show = [

    "task_id",
    "question",

    "reference_mutations",
    "reference_samples",

    "gemini_status",
    "gemini_mutations",
    "gemini_samples",
    "gemini_task_success",
    "gemini_latency",
    "gemini_interaction_turns",
    "gemini_api_retries",

    "fsm_status",
    "fsm_mutations",
    "fsm_samples",
    "fsm_task_success",
    "fsm_latency",
    "fsm_interaction_turns",

    "mutation_match",
    "sample_match"

]


if not benchmark_table.empty:

    benchmark_view = benchmark_table[

        [
            column

            for column in columns_to_show

            if column in benchmark_table.columns
        ]

    ]

else:

    benchmark_view = pd.DataFrame({

        "Message": [
            "Run benchmark.py to generate results."
        ]

    })


# ==================================================
# LOAD FINAL EVALUATION METRICS
# ==================================================

if EVALUATION_PATH.exists():

    metrics_view = pd.read_csv(

        EVALUATION_PATH,

        keep_default_na=False

    )

else:

    metrics_view = pd.DataFrame({

        "Metric": ["Evaluation"],

        "Gemini": ["Not available"],

        "FSM": ["Not available"]

    })


# ==================================================
# LOAD COMPARISON GRAPHS
# ==================================================

def get_graph(filename):

    path = GRAPHS_DIR / filename

    return str(path) if path.exists() else None


# ==================================================
# BENCHMARK SUMMARY
# ==================================================

def benchmark_summary():

    if benchmark_table.empty:

        return "No benchmark results available."

    total = len(benchmark_table)

    lines = [

        "### Experiment Summary",

        f"**Total benchmark tasks:** {total}"

    ]

    if "gemini_api_retries" in benchmark_table.columns:

        retries = pd.to_numeric(

            benchmark_table["gemini_api_retries"],

            errors="coerce"

        )

        lines.append(

            f"**Total Gemini API retries:** "
            f"{retries.sum(min_count=1)}"

        )

    for column, label in [

        ("mutation_match", "Mutation agreement"),

        ("sample_match", "Sample agreement")

    ]:

        if column in benchmark_table.columns:

            values = (

                benchmark_table[column]

                .astype(str)

                .str.lower()

                .map({

                    "true": 1,

                    "false": 0,

                    "1": 1,

                    "0": 0

                })

                .dropna()

            )

            if not values.empty:

                lines.append(

                    f"**{label}:** "
                    f"{values.mean() * 100:.2f}% "
                    f"({len(values)} comparable tasks)"

                )

    return "\n\n".join(lines)


# ==================================================
# CUSTOM QUERY EXECUTION
# ==================================================

def run_custom_comparison(question):

    empty_table = pd.DataFrame()

    if not question or not question.strip():

        return (

            "Please enter a genomic query.",

            "",

            "",

            "",

            empty_table

        )

    question = question.strip()


    # ----------------------------------------------
    # GEMINI EXECUTION
    # ----------------------------------------------

    try:

        gemini = run_agent_query(question)

    except Exception as error:

        return (

            "## Gemini Error\n\n" + str(error),

            "FSM was not executed.",

            "Comparison unavailable.",

            "GMQL query unavailable.",

            empty_table

        )


    arguments = gemini.get("arguments") or {}

    if not isinstance(arguments, dict):

        arguments = {}


    gemini_status = gemini.get(

        "status", "unknown"

    )

    gemini_mutations = gemini.get(

        "n_mutations"

    )

    gemini_samples = gemini.get(

        "n_samples"

    )

    gemini_latency = gemini.get(

        "latency_seconds"

    )

    gemini_explanation = gemini.get(

        "explanation"

    ) or "No explanation available."


    # ----------------------------------------------
    # GEMINI RESULT DISPLAY
    # ----------------------------------------------

    gemini_markdown = "\n".join([

        "## Gemini + RAG Agent",

        "",

        "### Extracted Parameters",

        "",

        "```json",

        json.dumps(arguments, indent=2),

        "```",

        "",

        f"**Status:** `{gemini_status}`",

        "",

        f"**Mutation records:** {gemini_mutations}",

        "",

        f"**Distinct samples:** {gemini_samples}",

        "",

        f"**Latency:** {gemini_latency} seconds",

        "",

        "### Execution Metrics",

        "",

        f"Proposed actions: "
        f"{gemini.get('proposed_actions', 'N/A')}",

        "",

        f"Valid actions: "
        f"{gemini.get('valid_actions', 'N/A')}",

        "",

        f"Execution attempts: "
        f"{gemini.get('execution_attempts', 'N/A')}",

        "",

        f"Execution errors: "
        f"{gemini.get('execution_errors', 'N/A')}",

        "",

        f"Interaction turns: "
        f"{gemini.get('interaction_turns', 'N/A')}",

        "",

        f"Query retries: "
        f"{gemini.get('query_retries', 'N/A')}",

        "",

        f"Explanation correctness: "
        f"{gemini.get('explanation_correct', 'N/A')}",

        "",

        "### Result Explanation",

        "",

        gemini_explanation

    ])

    if gemini.get("error"):

        gemini_markdown += (

            "\n\n**Error:** "

            + str(gemini["error"])

        )


    # ----------------------------------------------
    # PREVIEW MATCHING MUTATION RECORDS
    # ----------------------------------------------

    preview = pd.DataFrame()

    if gemini_status in ("ok", "empty") and arguments:

        try:

            backend_result = qe.execute_query(

                **arguments

            )

            data = backend_result.get("data")

            if isinstance(data, pd.DataFrame):

                preview = data.head(10).copy()

        except Exception:

            preview = pd.DataFrame()


    # ----------------------------------------------
    # EXTRACT STRUCTURED PARAMETERS
    # ----------------------------------------------

    chromosome = arguments.get("chromosome")

    variant = arguments.get(

        "variant_classification"

    )

    assembly = arguments.get("assembly")


    # ----------------------------------------------
    # FSM BASELINE
    # ----------------------------------------------

    fsm_status = "unsupported"

    fsm_mutations = None

    fsm_samples = None

    fsm_latency = None


    if not chromosome or not variant:

        fsm_markdown = "\n".join([

            "## FSM Baseline",

            "",

            "The FSM requires both:",

            "",

            "- Chromosome",

            "- Variant classification"

        ])


    elif assembly and assembly != qe.KNOWN_ASSEMBLY:

        fsm_status = "assembly_mismatch"

        fsm_markdown = (

            "## FSM Baseline\n\n"

            f"Requested assembly: `{assembly}`\n\n"

            f"Dataset assembly: "
            f"`{qe.KNOWN_ASSEMBLY}`"

        )


    elif gemini_status not in ("ok", "empty"):

        fsm_markdown = (

            "## FSM Baseline\n\n"

            "FSM execution skipped because Gemini "
            "did not return a successful query."

        )


    else:

        try:

            start = time.perf_counter()

            fsm = FSMBaseline()

            fsm_data, fsm_status = fsm.run([

                chromosome,

                variant

            ])

            fsm_latency = round(

                time.perf_counter() - start,

                6

            )

            fsm_metrics = fsm.get_metrics()

            if fsm_data is not None:

                fsm_mutations = len(fsm_data)

                fsm_samples = fsm_data[

                    "Tumor_Sample_Barcode"

                ].nunique()


            fsm_explanation = (

                fsm_metrics.get("explanation")

                or "No explanation available."

            )


            fsm_markdown = "\n".join([

                "## FSM Baseline",

                "",

                "### Structured Inputs",

                "",

                f"**Chromosome:** `{chromosome}`",

                "",

                f"**Variant:** `{variant}`",

                "",

                f"**Status:** `{fsm_status}`",

                "",

                f"**Mutation records:** {fsm_mutations}",

                "",

                f"**Distinct samples:** {fsm_samples}",

                "",

                f"**Latency:** {fsm_latency} seconds",

                "",

                "### Execution Metrics",

                "",

                f"Proposed actions: "
                f"{fsm_metrics.get('proposed_actions')}",

                "",

                f"Valid actions: "
                f"{fsm_metrics.get('valid_actions')}",

                "",

                f"Execution attempts: "
                f"{fsm_metrics.get('execution_attempts')}",

                "",

                f"Execution errors: "
                f"{fsm_metrics.get('execution_errors')}",

                "",

                f"Interaction turns: "
                f"{fsm_metrics.get('interaction_turns')}",

                "",

                f"Query retries: "
                f"{fsm_metrics.get('query_retries')}",

                "",

                f"State transitions: "
                f"{fsm_metrics.get('transition_count')}",

                "",

                f"Explanation correctness: "
                f"{fsm_metrics.get('explanation_correct')}",

                "",

                "### Result Explanation",

                "",

                fsm_explanation

            ])


            # FSM transition trace

            fsm_markdown += (

                "\n\n### State Transition Trace\n\n"

                "```text\n"

                + "\n".join(fsm.transcript)

                + "\n```"

            )


        except Exception as error:

            fsm_status = "execution_failure"

            fsm_markdown = (

                "## FSM Execution Error\n\n"

                + str(error)

            )


    # ----------------------------------------------
    # COMPARE BOTH AGENTS
    # ----------------------------------------------

    if (

        gemini_status in ("ok", "empty")

        and

        fsm_status in ("ok", "empty_result")

        and

        gemini_mutations is not None

        and

        fsm_mutations is not None

        and

        gemini_samples is not None

        and

        fsm_samples is not None

    ):

        mutation_match = (

            gemini_mutations == fsm_mutations

        )

        sample_match = (

            gemini_samples == fsm_samples

        )


        comparison_markdown = "\n".join([

            "## Agent Comparison",

            "",

            "| Metric | Gemini + RAG | FSM |",

            "|---|---:|---:|",

            f"| Mutation records | "
            f"{gemini_mutations} | {fsm_mutations} |",

            f"| Distinct samples | "
            f"{gemini_samples} | {fsm_samples} |",

            f"| Latency (seconds) | "
            f"{gemini_latency} | {fsm_latency} |",

            "",

            f"**Mutation counts match:** "
            f"{mutation_match}",

            "",

            f"**Sample counts match:** "
            f"{sample_match}",

            "",

            "Note: This custom-query demonstration "
            "passes Gemini-extracted parameters to the FSM. "
            "The formal benchmark uses independent inputs."

        ])


    else:

        comparison_markdown = (

            "## Agent Comparison\n\n"

            "Direct comparison is unavailable because "
            "one or both agents did not return "
            "comparable results."

        )


    # ----------------------------------------------
    # GMQL QUERY GENERATION
    # ----------------------------------------------

    if (

        chromosome

        and gemini_status in ("ok", "empty")

    ):

        try:

            adapter = GMQLAdapter()

            gmql_result = adapter.execute_filter(

                chromosome=chromosome,

                variant_classification=variant

            )


            gmql_markdown = "\n".join([

                "## Generated GMQL Query",

                "",

                "```text",

                gmql_result["query"],

                "```",

                "",

                f"**GMQL status:** "
                f"`{gmql_result['status']}`",

                "",

                gmql_result["message"]

            ])


        except Exception as error:

            gmql_markdown = (

                "## GMQL Error\n\n"

                + str(error)

            )


    else:

        gmql_markdown = (

            "## GMQL Query\n\n"

            "No GMQL query was generated."

        )


    # ----------------------------------------------
    # RETURN DASHBOARD OUTPUTS
    # ----------------------------------------------

    return (

        gemini_markdown,

        fsm_markdown,

        comparison_markdown,

        gmql_markdown,

        preview

    )


# ==================================================
# DASHBOARD STYLING
# ==================================================

CUSTOM_CSS = """

.gradio-container {

    max-width: 1500px !important;

    margin: auto !important;

}

#project-header {

    text-align: center;

    padding: 20px;

    margin-bottom: 15px;

}

#project-header h1 {

    font-size: 36px;

    font-weight: 700;

}

#project-header h2 {

    font-size: 20px;

    font-weight: 500;

}

"""


# ==================================================
# GRADIO DASHBOARD
# ==================================================

with gr.Blocks(

    title="AgentiQ-Genomics Dashboard",

    theme=gr.themes.Soft(),

    css=CUSTOM_CSS

) as dashboard:


    # ----------------------------------------------
    # HEADER
    # ----------------------------------------------

    gr.Markdown(

        """
        # AgentiQ-Genomics

        ## Grounding LLM Query Agents with
        Finite-State Verification

        Gemini 3.5 Flash Lite + RAG versus
        Finite-State Machine Baseline
        """,

        elem_id="project-header"

    )


    # ==============================================
    # TAB 1: DASHBOARD OVERVIEW
    # ==============================================

    with gr.Tab("Dashboard Overview"):


        gr.Markdown(

            "## Experimental Evaluation"

        )


        gr.Markdown(

            benchmark_summary()

        )


        gr.Markdown(

            "### Eight SRS Evaluation Metrics"

        )


        gr.Dataframe(

            value=metrics_view,

            interactive=False,

            label="Final Evaluation Results"

        )


        gr.Markdown(

            "## Comparative Performance Analysis"

        )


        # Accuracy and latency graphs

        with gr.Row():

            gr.Image(

                value=get_graph(

                    "accuracy_comparison.png"

                ),

                label="Accuracy and Reliability",

                interactive=False

            )


            gr.Image(

                value=get_graph(

                    "latency_comparison.png"

                ),

                label="Response Latency (Log Scale)",

                interactive=False

            )


        # Interaction and retry graphs

        with gr.Row():

            gr.Image(

                value=get_graph(

                    "interaction_comparison.png"

                ),

                label="User Interaction Turns",

                interactive=False

            )


            gr.Image(

                value=get_graph(

                    "retry_comparison.png"

                ),

                label="Automatic Query Retries",

                interactive=False

            )


        gr.Markdown(

            "## Detailed Benchmark Results"

        )


        gr.Dataframe(

            value=benchmark_view,

            interactive=False,

            label="20-Query Independent Benchmark"

        )


        gr.Markdown(

            """
            ## Experimental Limitations

            - Evaluation contains 20 supported genomic
              query tasks.

            - FSM receives independently specified
              reference inputs during the formal benchmark.

            - FSM latency excludes human response time.

            - Gemini latency includes retrieval,
              API communication and retry waiting time.

            - Explanation correctness measures numerical
              consistency of Python-generated summaries.

            - API retries and genomic query retries
              are measured separately.

            - Task correctness checks reference parameters
              and result counts.

            - Live GMQL execution is not configured.

            - Hybrid finite-state verification of Gemini
              actions remains future work.
            """

        )


    # ==============================================
    # TAB 2: CUSTOM QUERY
    # ==============================================

    with gr.Tab("Custom Query"):


        gr.Markdown(

            "## Interactive Genomic Query Assistant"

        )


        gr.Markdown(

            "Enter a natural-language genomic query "
            "to retrieve mutation records and compare "
            "Gemini with the FSM baseline."

        )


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


        gr.Examples(

            examples=[

                ["Show missense mutations on chromosome 7"],

                ["Find nonsense mutations on chromosome 1"],

                ["Show silent mutations on chromosome 5"],

                ["Show missense mutations on chromosome 17"],

                ["Show all mutations on chromosome 7"]

            ],

            inputs=query_input

        )


        # Side-by-side agent results

        with gr.Row():

            with gr.Column():

                gemini_output = gr.Markdown(

                    "## Gemini + RAG Agent"

                )


            with gr.Column():

                fsm_output = gr.Markdown(

                    "## FSM Baseline"

                )


        comparison_output = gr.Markdown()


        gmql_output = gr.Markdown()


        gr.Markdown(

            "## First 10 Matching Mutation Records"

        )


        mutation_table = gr.Dataframe(

            interactive=False,

            label="TCGA Mutation Records"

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


    # ----------------------------------------------
    # FOOTER
    # ----------------------------------------------

    gr.Markdown(

        """
        ---

        **AgentiQ-Genomics | Academic Research Project**

        This system is intended for genomic data exploration
        and research evaluation. It is not intended for
        clinical diagnosis or medical decision-making.
        """

    )


# ==================================================
# LAUNCH DASHBOARD
# ==================================================

if __name__ == "__main__":

    dashboard.launch(

        share=False,

        debug=True

    )
