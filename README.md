# DocuMind AI

Local, evidence-grounded document intelligence application. FastAPI + React + Tailwind, SQLite, MiniLM embeddings, FAISS, BM25, reciprocal rank fusion and optional cross-encoder reranking. Built on the supplied Colab experiments.

## Windows quick start
1. Extract this ZIP to a normal folder (not inside the archive). Install Python 3.11 or 3.12 and Node.js 22 LTS if missing; check `python --version`, `node --version`, `npm --version` in CMD.
2. Double-click `setup_windows.bat`. It creates `.venv`, installs Python and Node dependencies, builds the frontend, and creates `.env` if absent. Internet access is required; PyTorch can be a large download.
3. Open `.env` in Notepad or VS Code and set `GROQ_API_KEY=your_actual_key`. Obtain a fresh key at https://console.groq.com/keys. Never commit this file. Use a rotated key if any previous key was exposed.
4. Double-click `start_windows.bat`. Open http://127.0.0.1:8000 . API docs: http://127.0.0.1:8000/docs . Keep the terminal open; Ctrl+C stops the server. First semantic search or upload downloads the embedding model; Deep Search additionally downloads the reranker. Search-only mode avoids the Groq API.

Manual CMD equivalent (run from project root):
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
copy .env.example .env
cd frontend
npm install
npm run build
cd ..
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```
Do not run the copy command over an existing configured `.env`. For frontend development, run `npm run dev` in `frontend` and keep the backend on port 8000. Vite proxies `/api` to FastAPI; the built frontend is served by FastAPI on the same origin.

## Features
- Select document scope, ask independent questions, or run retrieval-only search.
- Four modes: fast BM25, balanced Hybrid RRF Top-5, extended Hybrid Top-10, experimental deep reranking.
- Upload multiple PDFs (processed individually), inspect evidence and open source PDF pages, remove files, restore sample library.
- Compare selected documents using extended retrieval. Coverage of every selected document is not guaranteed.
- SQLite history of individual questions; no multi-turn conversational memory.
- Evaluation dashboard uses actual supplied benchmark CSVs and plots, not synthetic numbers.

## Architecture
`React → FastAPI → retrieval (FAISS + BM25 + RRF / optional reranker) → Groq → citation ID validation`. SQLite stores document metadata and question history; uploaded PDFs/chunks/vectors are stored under `runtime/`. The original 684-chunk V3 index is reused when the full benchmark collection is active. Selected subsets and new uploads use a rebuilt in-memory index over saved vectors. No model retraining is required. Arbitrary new uploads preserve references and appendices instead of applying benchmark-specific removal rules; OCR-only PDFs may not work. Document summarization is available via a question, not a dedicated exhaustive summarization workflow.

## Development benchmark (supplied results)
18 answerable questions, two provisional out-of-scope questions, 216 retrieval metric rows and 40 generated answers. Hybrid Top-5 known-evidence recall 0.5417, hit rate 0.6667, MRR 0.4074; Top-10 hit rate 0.8333. Citation ID validity after normalization 36/36; this does not establish factual correctness or claim-level citation support. Relevance labels are incomplete and this is not a held-out test set. The benchmark is small; scores are not general accuracy. Top-5 and Top-10 observed mean response times were 8.57 and 15.39 seconds respectively. These are Colab experiment results, not local application performance.

## Tests and Docker
Run `.venv\Scripts\python.exe -m pytest -q` from the root. Five offline tests passed in the packaging environment (assets, normalization, RRF, API/library lifecycle, mocked answer persistence). Full dependency install, frontend build, live Groq calls, and actual model inference were not verified there because external package/model downloads were unavailable. Docker configuration is included but untested: create `.env`, then `docker compose up --build`; open the same localhost URL.

## Privacy and limitations
This is a single-user localhost development application, not a public multi-tenant service. There is no authentication. Do not expose its port publicly; add authentication, authorization, upload resource limits, sandboxing, and HTTPS before hosting. Retrieved excerpts and questions are transmitted to Groq for generation; local SQLite stores the responses and excerpts. Removing a document does not remove prior history; clear history separately. PDF input and LLM output are untrusted. Prompt rules and citation ID validation are not guarantees against prompt injection or hallucination. Never submit secrets or confidential PDFs without permission. Review licenses and redistribution rights before publishing raw papers, extracted passages, and derived assets; `.gitignore` excludes those by default. A public code-only clone will require separately supplied benchmark assets. Original Colab notebooks were not present in the uploaded archive; save them from Drive separately if desired.
