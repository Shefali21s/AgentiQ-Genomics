
# AgentiQ-Genomics

## Grounding LLM Query Agents with Finite-State Verification

AgentiQ-Genomics is a research-oriented genomic query assistance
system that compares a deterministic Finite-State Machine (FSM)
baseline with a Large Language Model (LLM) agent supported by
Retrieval-Augmented Generation (RAG).

Both approaches use a shared Python-based query engine operating
on TCGA-derived genomic mutation data.

## Project Objectives

- Simplify genomic data querying.
- Implement a deterministic FSM baseline.
- Implement natural-language genomic query assistance.
- Integrate Gemini with native function calling.
- Ground query planning using genomic schema information.
- Compare execution results and response latency.
- Provide an interactive dashboard for genomic queries.
- Generate GMQL queries from structured parameters.

## Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Gemini 3.5 Flash Lite
- Gemini API
- Native Function Calling
- TF-IDF
- Cosine Similarity
- Retrieval-Augmented Generation
- Finite-State Machine
- Gradio
- TCGA-derived genomic data
- GMQL
- Git and GitHub

## System Architecture

The system provides two genomic query-assistance approaches.

### FSM Baseline

The FSM follows predefined states and transitions to collect
chromosome and mutation-classification parameters.

The collected parameters are passed to the shared query engine
for execution.

### Gemini Agent

The Gemini agent processes natural-language requests using
the following workflow:

1. Receive the user's genomic query.
2. Retrieve relevant knowledge-base documents.
3. Supply retrieved context to Gemini.
4. Generate structured parameters through native function calling.
5. Execute the query through the shared Python backend.
6. Return mutation counts, sample counts and execution status.

### RAG Component

The retrieval component uses TF-IDF vectorization and cosine
similarity to identify relevant genomic context.

The knowledge base contains:

- Dataset schema
- Allowed values
- Supported operations
- Example genomic queries

### GMQL Adapter

The GMQL adapter converts structured genomic parameters into
GMQL query strings.

Live GMQL execution requires additional backend configuration
and is not currently implemented.

## Dataset

The project uses TCGA-derived somatic mutation data obtained
from the NCI Genomic Data Commons.

Dataset characteristics documented in the project SRS:

| Property | Value |
|---|---|
| Data format | Mutation Annotation Format (MAF) |
| Number of MAF files | 40 |
| Mutation records | 4,363 |
| Distinct tumor sample barcodes | 39 |
| Genome assembly | GRCh38 |
| Number of attributes | 140 |

The exact GDC project and dataset release require confirmation.

Distinct tumor sample barcodes do not necessarily represent
distinct patients.

## Project Structure

    AgentiQ-Genomics/
    |
    |-- data/
    |-- experiments/
    |-- knowledge_base/
    |-- notebooks/
    |-- scripts/
    |-- tests/
    |
    |-- agentiq_orchestrator.py
    |-- benchmark.py
    |-- compare_agents.py
    |-- dashboard.py
    |-- evaluation_metrics.py
    |-- fsm_baseline.py
    |-- gemini_agent.py
    |-- gmql_adapter.py
    |-- llm_agent.py
    |-- query_engine.py
    |-- rag_retriever.py
    |-- test_gmql.py
    |
    |-- requirements.txt
    |-- requirements_lock.txt
    |-- README.md
    |-- .gitignore

## Installation

Clone the GitHub repository and navigate to the project directory.

Create a Python virtual environment:

    python -m venv venv

Activate the virtual environment on Windows:

    .\venv\Scripts\Activate.ps1

Install the tested dependencies:

    python -m pip install -r requirements_lock.txt

Check dependency compatibility:

    python -m pip check

## API Configuration

Configure the Gemini API key using an environment variable:

    $env:GEMINI_API_KEY="YOUR_API_KEY"

API credentials must not be committed to GitHub.

The processed genomic dataset must also be available at the
location expected by query_engine.py.

## Running the Application

### FSM Baseline

    python fsm_baseline.py

### Gemini Agent

    python gemini_agent.py

### Custom Query Comparison

    python compare_agents.py

### Benchmark

    python benchmark.py

### Evaluation Metrics

    python evaluation_metrics.py

### GMQL Adapter Test

    python test_gmql.py

### Interactive Dashboard

    python dashboard.py

Open the following address in a browser:

    http://127.0.0.1:7860

## Dashboard Features

The Gradio dashboard provides two main sections:

### Dashboard Overview

- Benchmark results
- Gemini execution success rate
- FSM execution success rate
- Mutation-count agreement
- Sample-count agreement
- Average response latency

### Custom Query

- Natural-language genomic query input
- Gemini-extracted parameters
- FSM execution results
- Mutation and sample counts
- Result comparison
- Generated GMQL query
- First ten matching mutation records

## Example Query

    Show missense mutations on chromosome 7

Structured parameters:

    chromosome: chr7
    variant_classification: Missense_Mutation

Verified reference result:

- Mutation records: 129
- Distinct samples: 33

## Preliminary Benchmark Results

The local implementation was evaluated using 20 genomic queries.

| Metric | Observed Value |
|---|---:|
| Total queries | 20 |
| Gemini execution success rate | 100% |
| FSM execution success rate | 100% |
| Mutation-count agreement | 100% |
| Sample-count agreement | 100% |
| Mean Gemini latency | 1.665 seconds |
| Mean FSM latency | 0.0040 seconds |

These values describe the recorded preliminary experiment.

The current comparison supplies Gemini-extracted parameters
to the FSM. Therefore, result agreement does not establish
independent task accuracy.

The latency measurements also cover different processing stages
and should not be interpreted as a controlled end-to-end
performance comparison.

## Evaluation Metrics

The project defines the following evaluation metrics:

1. Task Success Rate
2. Valid Action Rate
3. Execution Error Rate
4. Mean Response Latency
5. Median Response Latency
6. Mean Interaction Turns
7. Mean Retry Count
8. Explanation Correctness

Full instrumentation of all eight metrics remains pending.

## Limitations

- Limited genomic query operations.
- Dependency on external Gemini API availability.
- Limited RAG knowledge base.
- Preliminary benchmark uses dependent FSM inputs.
- Independent benchmark validation remains pending.
- Comprehensive negative-query testing remains pending.
- Live GMQL execution is not configured.
- Hybrid finite-state verification remains future work.

## Future Work

- Independent FSM-versus-Gemini benchmarking.
- Complete evaluation metric instrumentation.
- Live GMQL backend integration.
- Expanded genomic query operations.
- Improved error handling and explanation validation.
- Hybrid FSM-based verification of LLM actions.

## Team Members

- Shefali Upadhyay
- Ritika Tyagi
- Rishika Goyal

## Under the Guidance of

Dr. Surbhi Saraswat

## Institution

School of Computer Science

University of Petroleum and Energy Studies (UPES)

Dehradun, Uttarakhand, India

## Disclaimer

This project is intended for academic and research purposes.
It is not designed for clinical diagnosis or medical
decision-making.
