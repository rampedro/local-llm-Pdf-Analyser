# Local PDF and DOCX Category Extractor

An experimental collection of Python implementations for extracting structured research details from local PDF and DOCX files. The versioned directories (`v1`–`v8`) represent separate iterations, not a single stable release. This guide documents the direct extraction path in `v5`.

## What it does

The `v5` command-line flow reads text from a PDF or DOCX, inserts up to 3,000 characters into the category-extraction prompt, and asks a locally served Ollama model to produce a textual response. The repository also contains separate retrieval/indexing experiments using LlamaIndex and Chroma; those paths vary by version and are not required for the command below.

```mermaid
flowchart LR
    A[PDF or DOCX] --> B[PyMuPDF or python-docx]
    B --> C[Extracted text]
    C --> D[Prompt template<br/>first 3,000 characters]
    D --> E[Local Ollama model]
    E --> F[Text response for review]
```

## Requirements

- Python 3.10 or later
- [Ollama](https://ollama.com/) installed and running locally
- The model used by the `v5` direct extraction path: `granite3.1-dense:2b`

The repository does not currently provide a pinned dependency lockfile. Install the libraries imported by the selected version in an isolated environment; the following covers the `v5` examples:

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

## Run the `v5` example

From the repository root:

```bash
python v5/app.py
```

Choose option `1` and provide a PDF or DOCX path when prompted. Keep documents in a location appropriate for local processing; generated model responses should be checked against the source document.

### Example

Input:

```text
Choose: 1
Enter the path of the file to extract categories from: v5/docs/research-paper.pdf
```

Illustrative response shape (the actual wording depends on the document and model):

```text
Title: Example paper title
Datasets: Example dataset named in the document
Methods: Methods explicitly described in the document
```

## Limitations

- The direct `v5` path truncates its prompt context to 3,000 characters; relevant details later in a document may be missed.
- Responses are free-form text, not schema-validated JSON, and the implementation does not attach citations to extracted fields.
- The versioned examples have different dependencies and behavior. Review the chosen version before using it; outputs are research aids, not verified facts.
- This project does not provide a production service, access controls, or a clinical decision system.

## Contributing

Keep changes focused, document the affected version, and include a reproducible example when changing extraction behavior. Never commit private documents, generated model output containing sensitive information, or credentials.

## License

See [LICENSE](LICENSE).
