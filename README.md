# Local Research-Document Extraction Experiments

This repository contains versioned Python experiments for extracting text and research metadata from PDF and DOCX documents with local language models. The examples combine PyMuPDF or `python-docx` text extraction with Ollama prompts; some versions also explore embeddings, ChromaDB, and LlamaIndex retrieval.

The repository is exploratory rather than a packaged application. The most direct, runnable category-extraction path documented here is `v5/app.py`. It sends the first 3,000 characters of extracted text to the configured Ollama model and prints a free-form response. It does **not** currently validate JSON schemas, attach citations, or coordinate multiple agents.

## Current extraction path (`v5`)

```mermaid
flowchart LR
    A[PDF or DOCX] --> B[PyMuPDF or python-docx]
    B --> C[Extract document text]
    C --> D[Prompt template<br/>first 3,000 characters]
    D --> E[Ollama<br/>granite3.1-dense:2b]
    E --> F[Free-form extraction text]
    F --> G[Human checks source document]
```

The repository also contains separate RAG prototypes. Their implementation differs by version; they are not required for the direct extraction example below.

## Requirements

- Python 3.10 or later
- Ollama installed and running locally
- The direct `v5` path uses the Ollama model `granite3.1-dense:2b`

There is no checked-in dependency lockfile. In a virtual environment, install the packages imported by the `v5` scripts:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
python -m pip install numpy scikit-learn pygam chromadb ollama \\
  llama-index-core llama-index-llms-ollama \\
  llama-index-embeddings-huggingface llama-index-vector-stores-chroma \\
  pymupdf python-docx
```

In another terminal, start Ollama and fetch the model:

```bash
ollama serve
ollama pull granite3.1-dense:2b
```

## Run and sample I/O

From the repository root:

```bash
python v5/app.py
```

Choose `1` and enter a local PDF or DOCX file path. For example:

```text
=== PDF/DOCX Category Extraction & Research Helper ===
1) Extract categories from a file
2) Analyze text stats (toy GAM demo)
0) Exit
Choose: 1
Enter the path of the file to extract categories from: ./papers/example.pdf
```

The response depends on the document and local model. It is printed as free-form text, for example:

```text
Extracting categories from file: ./papers/example.pdf

=== Extracted Categories ===
Title: <title inferred from the supplied document text>
Datasets: <datasets mentioned in the supplied document text>
```

The sample is illustrative: output is not deterministic, structured JSON, or guaranteed to include citations. Check each extracted value against the source.

## Repository map

- `v1/`–`v8/` — independent iterations with differing extraction and retrieval experiments
- `v5/app.py` — interactive CLI and direct PDF/DOCX extraction path described above
- `v5/agent.py` — Ollama embedding/retrieval experiments and a LlamaIndex query engine
- `v5/prompts.py` — category extraction prompt

## Known limitations

- Direct extraction truncates document text to 3,000 characters; relevant content later in the file can be omitted.
- Outputs are free-form and do not have field-level source citations or deterministic schema checks.
- Local inference requires compatible Ollama models to be installed; RAG code paths have additional dependencies and model requirements.
- The versioned scripts contain experimental code and should be inspected before use. This repository is not a validated clinical, legal, or research decision system.
- Documents are processed by local software, but review Ollama configuration and model provenance before using confidential material.

## Interview design exercise: automated documentation pipeline

The following is a **proposed system-design exercise**, not a feature currently implemented in this repository. A production design could parse documentation into typed blocks, run examples in an isolated environment, and separate draft generation from independent verification. Keep schema validation deterministic and outside the LLM; require a person to approve changes before publication.

```mermaid
flowchart LR
    A[Git push or source event] --> B[Markdown and OpenAPI AST extractor]
    B --> C[Sandboxed example runner]
    C --> D[Planner agent<br/>draft with versioned RAG sources]
    D --> E[Verifier agent<br/>check claims against retrieved spans]
    E --> F[Deterministic schema and diff evaluator]
    F -->|checks pass| G[Human review UI and pull request]
    F -->|failure| H[Diagnostic report]
    H --> G
    G --> I[Static site publish after approval]
```

Useful evaluation cases for a future implementation include rejecting invented API parameters, detecting stale source versions, checking that each factual claim maps to a retrieved source span, and reporting rate-limit failures without silently treating them as successful output. The review UI should expose the proposed diff, source references, execution logs, schema errors, and retry status so a reviewer can make an informed decision. Retries should be bounded and distinguish transient rate limits from invalid output.

For high-volume evaluation, a D3 view could chart citation coverage, schema failures, and execution outcomes by SDK version. A small dependency graph can use WebGL only if repository and symbol counts make canvas rendering useful; visualizations should complement, not replace, accessible tables and textual diagnostics. Any Cyber-Gold/Emerald-Leaf palette or glass-like styling would be a future design choice, not a feature of this CLI; use text and icons as well as color to communicate validation state.

## Contributing

Keep changes scoped to a documented version, include reproducible input and output examples, and distinguish implemented behavior from design proposals. Do not commit private documents, generated output containing sensitive information, or credentials.

## License

See [LICENSE](LICENSE).
