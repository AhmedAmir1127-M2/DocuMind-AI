# DocuMind AI

**Evidence-grounded document intelligence with hybrid retrieval and conversational AI.**

![Python](https://img.shields.io/badge/Python-Backend-3776AB) ![React](https://img.shields.io/badge/React-Frontend-20232A) ![FastAPI](https://img.shields.io/badge/FastAPI-API-009688) ![RAG](https://img.shields.io/badge/RAG-Hybrid-black) ![Status](https://img.shields.io/badge/Status-Local%20demo-lightgrey)

DocuMind AI is a full-stack retrieval-augmented generation (RAG) application that lets users explore research papers, upload PDFs, ask follow-up questions and compare documents with inspectable supporting passages. It combines keyword retrieval and semantic vector search rather than relying on a language model alone.

**Project status:** Local application; no public hosted demo. The code-only repository requires benchmark assets that are not distributed here.

## Features

- Chat-first monochrome React interface with multi-turn conversations and saved chat threads.
- PDF attachments directly from the chat, document library and selectable evidence scope.
- Hybrid BM25 and FAISS retrieval with reciprocal rank fusion (RRF).
- Optional cross-encoder reranking and retrieval-only search.
- Groq-powered Markdown answers with inline source identifiers and expandable supporting passages.
- Multi-document comparison with per-document retrieval coverage (not a guarantee of relevance).
- Evaluation dashboard displaying measured retrieval and generation benchmark results.

## Application Preview

### Chat Workspace
![Workspace](docs/screenshots/01_workspace.jpeg)

### Context-Aware Conversations
![Conversation](docs/screenshots/02_conversation.jpeg)

### Interactive Citations
![Citations](docs/screenshots/03_citations.jpeg)

### Document Library
![Document Library](docs/screenshots/04_document_library.jpeg)

### Multi-Document Comparison
![Comparison](docs/screenshots/05_comparison.jpeg)

### Evaluation Dashboard
![Evaluation](docs/screenshots/06_evaluation.jpeg)


## System architecture

```mermaid
flowchart TD
    U[User] --> UI[React + Tailwind workspace]
    UI --> API[FastAPI]
    UI -->|PDF upload| API
    API --> P[PDF extraction and chunking]
    P --> E[MiniLM embeddings]
    P --> B[BM25 keyword index]
    E --> F[FAISS vector index]
    API --> Q[Question and recent chat context]
    Q --> B
    Q --> F
    B --> R[Reciprocal rank fusion]
    F --> R
    R --> X[Optional cross-encoder reranker]
    R --> C[Selected evidence]
    X --> C
    C --> G[Groq language model]
    Q --> G
    G --> V[Citation ID validation]
    V --> UI
    API <--> S[(SQLite history and document metadata)]
```

The diagram is conceptual: individual retrieval modes use different combinations of these stages. The original benchmark index is reused for the full sample collection; filtered scopes and uploads use an in-memory index over saved vectors.

## Technical stack

| Layer | Technology |
|---|---|
| Frontend | React, Vite, Tailwind CSS |
| Backend | Python, FastAPI |
| PDF processing | PyMuPDF / PyMuPDF4LLM |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions) |
| Dense retrieval | FAISS `IndexFlatIP`, normalized vectors |
| Sparse retrieval | BM25Okapi |
| Fusion | RRF, constant 60, 20 candidates |
| Optional reranker | `cross-encoder/ms-marco-MiniLM-L6-v2` |
| Generation | Groq, configured model `openai/gpt-oss-120b` |
| Persistence | SQLite and local files |
| Research | Google Colab, NumPy, pandas, Matplotlib |

## Retrieval modes

| Mode | Method | Returned passages |
|---|---|---:|
| Fast | BM25 | 5 |
| Balanced (default) | Hybrid RRF | 5 |
| Extended | Hybrid RRF | 10 |
| Deep (experimental) | Hybrid + cross-encoder | 5 |

## Research and evaluation

The development corpus comprises eight research papers (Transformer, BERT, Sentence-BERT, DPR, RAG, BEIR, RAG survey and RAGAS). The final V3 pipeline contains **684 indexed chunks** with a configured chunk size of 200 and overlap of 40. The evaluation includes 18 answerable questions with known evidence anchors, two provisional out-of-scope questions, 216 retrieval metric rows and 40 generated responses.

### Retrieval benchmark — Top 5

| Method | Known precision | Known recall | Hit rate | MRR | nDCG |
|---|---:|---:|---:|---:|---:|
| FAISS | 0.1222 | 0.3750 | 0.5000 | 0.2843 | 0.2843 |
| BM25 | 0.1444 | 0.4861 | 0.6111 | 0.3287 | 0.3408 |
| Advanced reranking | 0.1556 | 0.4722 | 0.6111 | 0.3074 | 0.3307 |
| **Hybrid RRF** | **0.1667** | **0.5417** | **0.6667** | **0.4074** | **0.4153** |

![Retrieval benchmark](results/formal_retrieval_evaluation.png)

Hybrid retrieval had the highest Top-5 scores among the tested methods. At Top-10, hybrid and BM25 both reached an 83.33% known-evidence hit rate; hybrid had higher MRR (0.4265 versus 0.3644). The reranker did not consistently improve this benchmark, so balanced hybrid retrieval is the default.

### Generation and citation evaluation

| Metric | Top 5 | Top 10 |
|---|---:|---:|
| Responses evaluated | 20 | 20 |
| Mean observed response time | 8.57 s | 15.39 s |
| Mean prompt tokens | 1,336.7 | 2,341.95 |
| Citation ID pass rate before normalization | 83.33% | 88.89% |
| Citation ID pass rate after normalization | 100% | 100% |
| Expected abstentions | 2/2 | 2/2 |

![Citation normalization results](results/citation_normalization_improvement.png)

These are development experiment results, not live production performance. Citation ID validity (36 answerable responses across both settings) does not prove factual correctness or claim-level evidence support. The known evidence labels are incomplete, the benchmark is small and not held out, and no aggregate human-verified answer accuracy score is claimed. Top-10 improves coverage at the cost of longer prompts and higher observed latency.

Source tables: [retrieval metrics](results/formal_retrieval_summary.csv), [generation metrics](results/generation_evaluation_summary.csv), [citation results](results/final_citation_summary.csv).

## Screenshots and demonstration

See [demo recording guide](docs/DEMO_GUIDE.md). Final-version screenshots and a recorded walkthrough are not yet included. The local application runs at `http://127.0.0.1:8000`; this address is not a public demo link.

## Repository structure

```text
backend/             FastAPI, retrieval engine, local storage
frontend/            React UI and Vite configuration
results/             Benchmark summaries and plots
tests/               Automated backend tests
docs/                Portfolio and asset documentation
production_config.json
requirements.txt
Dockerfile
compose.yaml
setup_windows.bat
start_windows.bat
```

Original research notebooks are to be added separately after review.

## Run locally (Windows)

### Prerequisites

Python 3.11 or 3.12 recommended, Node.js 22 LTS, Git, internet access for dependency/model downloads and a Groq API key for generated answers.

1. Clone the repository.

   ```cmd
   git clone https://github.com/AhmedAmir1127-M2/DocuMind-AI.git
   cd DocuMind-AI
   ```

2. Restore the required benchmark assets from a permitted local project copy, following [asset setup](docs/ASSETS.md). A fresh code-only clone is **not yet self-contained**; a reproducible corpus builder is not included.
3. Run `setup_windows.bat` to install dependencies and build the frontend.
4. Edit the generated `.env` locally and set `GROQ_API_KEY` using a key from [Groq Console](https://console.groq.com/keys). Never commit this file.
5. Run `start_windows.bat` and open `http://127.0.0.1:8000`.

The first model-backed search may download model weights. Retrieval-only mode does not require Groq generation. API documentation is at `http://127.0.0.1:8000/docs`.

Run backend tests from the project root:

```cmd
.venv\Scripts\python.exe -m pytest -q
```

Docker configuration is included but cloud deployment and Docker execution have not been verified. The local installation has been reported working; this documentation update does not independently rerun the live application.

## Limitations and privacy

This is a local, single-user development application, not a secure multi-tenant service. Uploaded files and history share local storage; do not expose the service publicly without authentication, authorization, isolation and resource limits. Questions and selected excerpts are sent to Groq for generation. Scanned PDFs without extractable text may require OCR, which is not included. Citation checking does not eliminate hallucinations or prompt injection. Review redistribution rights for research papers and derived assets before sharing them. No project-wide open-source license has been selected.

## Future work

- Reproducible benchmark asset bootstrap with documented redistribution permissions.
- Larger held-out evaluation and claim-level faithfulness assessment.
- User isolation, authentication and resource-limited public deployment.
- OCR and further retrieval optimization.
