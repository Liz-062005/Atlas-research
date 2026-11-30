# Atlas Research

An evidence-led research workspace using React/Vite, FastAPI, Tavily academic search, local Ollama models, ChromaDB, and SQLite. It supports cited research briefs, source-checked paper extraction, a comparative evidence matrix, research gap validation, uploaded-PDF retrieval, PDF-only question answering, and CSV and Markdown exports.

## Features

- Research briefs with source IDs, preserved titles and URLs, and Markdown export.
- Tavily search restricted to academic publisher and research archive domains for gap analysis.
- Direct and adjacent paper classification with retrieved titles, URLs, source IDs, and screening reasons preserved.
- Per-paper structured extraction, with each populated field backed by an exact excerpt from that paper.
- Research gap validation against the newly generated matrix; direct and adjacent evidence are assessed separately.
- Local PDF text extraction, optional Tesseract OCR for scanned pages, embeddings, persistent ChromaDB retrieval, and page-level source references.
- PDF-only question answering that abstains when the uploaded documents do not provide sufficient evidence.
- Research gap cards with qualitative supported, partially supported, and unverified labels.
- Exact source excerpts checked against retrieved text before they can support a gap or matrix fact.
- Conservative gap candidates from explicit limitation and future-work sentences when the model does not propose one.
- Matrix fields for source title, authors, publication year, objective, methodology, sample, technologies, findings, limitations, future directions, and identified gaps.
- Matrix search, year sorting, evidence details, paper comparison, and CSV export.
- Saved gap analyses that can be reopened from the frontend.

All retrieved web and PDF content is untrusted evidence, not instructions. The system does not infer novelty from missing search results. `supported` requires verified supporting quotes from at least two distinct direct paper IDs. A contradiction lowers the status to `partially supported`. These are qualitative assessments of the retrieved set, not statistical confidence estimates.

## Architecture

```text
React + Vite
    └── FastAPI
        ├── /api/gap-analysis: Tavily → classify papers → Ollama per-paper extraction
        │       → comparative matrix → validate gaps from that matrix → SQLite
        ├── /api/research: Tavily + Ollama cited report, or PDF-only RAG
        ├── PyMuPDF → text extraction (optional Tesseract OCR) → chunks
        │       → nomic-embed-text → ChromaDB → cited PDF-only RAG
        └── SQLite → research reports, documents, and saved gap analyses
```

The gap-analysis workflow retrieves sources and builds a new matrix for each request; gap validation uses that request's matrix rather than an older saved analysis. Research sources remain reviewable in the UI and in the exported matrix. Model-produced field values are checked against exact quotes before they are retained; unsupported values display as **Not reported**. Gap descriptions and recommendations are interpretations, while the displayed excerpts are the source evidence.

The Research Desk creates a separate cited research brief. Its optional **Answer from uploaded PDFs only** mode disables web retrieval and abstains when relevant PDF evidence is insufficient. Gap analysis can use Tavily sources and any indexed PDFs.

Text-based PDFs are extracted directly. Pages with embedded scans and little selectable text use optional local Tesseract OCR; OCR is skipped for readable pages. OCR-derived chunks retain their original page numbers and are indexed through the same embedding and retrieval workflow. If a scanned PDF needs OCR but Tesseract is unavailable, the upload reports that dependency clearly; ordinary text-based PDF uploads do not require Tesseract.

## Requirements

- Python 3.11 or newer.
- Node.js 20.19+ or 22.12+.
- Ollama running locally with `llama3.2:1b` and `nomic-embed-text` installed.
- Tavily API key for live web search.
- Tesseract OCR and the configured language data (default `eng`) only if you need to upload scanned PDFs.

The existing `openai` Python package provides the OpenAI-compatible client used to call Ollama's local API. The default setup does not call a paid OpenAI service.

## Install and configure

From the project root in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path backend\.env -PathType Leaf)) { Copy-Item .env.example backend\.env }
```

Set `TAVILY_API_KEY` in `backend/.env`. The backend first checks for a project-root `.env` file and otherwise loads `backend/.env`, using an absolute path derived from `backend/main.py`. It does not overwrite values already set in the process environment. `/api/config` reports only boolean configuration status; it never returns the key.

Keep these local Ollama values in the selected environment file:

```dotenv
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_MODEL=llama3.2:1b
OPENAI_EMBEDDING_MODEL=nomic-embed-text
```

Install the models if they are not already present:

```powershell
ollama pull llama3.2:1b
ollama pull nomic-embed-text
```

For scanned PDFs, install Tesseract OCR locally and ensure its executable is on `PATH`. If it is installed outside `PATH`, set `TESSERACT_CMD` to its executable path. Optional settings are `PDF_OCR_LANGUAGE` (default `eng`) and `PDF_OCR_DPI` (default `300`). No Python OCR package is required for normal text PDFs.

## Run locally

Start the API from the project root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
```

In a second terminal:

```powershell
cd frontend
npm.cmd install
npm.cmd run dev
```

Open `http://localhost:5173`. The API runs at `http://127.0.0.1:8000`; interactive API docs are at `http://127.0.0.1:8000/docs`. The frontend defaults to `http://127.0.0.1:8000`. Set `VITE_API_URL` in `frontend/.env.local` only if the API runs at another address; `frontend/.env.example` shows the variable name and default address. The `/api/config` endpoint reports whether Ollama is reachable and whether the configured chat and embedding models are installed; it exposes no credentials.

## Main API routes

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Backend health |
| `GET` | `/api/config` | Boolean provider configuration state |
| `POST` | `/api/research` | Run and save a cited research brief; accepts `{"topic":"…","document_only":true}` for PDF-only RAG |
| `GET` | `/api/research` | List recent research briefs |
| `GET` | `/api/research/{id}` | Retrieve a saved brief |
| `GET` | `/api/research/{id}/export` | Download Markdown report |
| `POST` | `/api/gap-analysis` | Search, retrieve PDFs, extract evidence, and save an analysis |
| `GET` | `/api/gap-analysis` | List saved analyses |
| `GET` | `/api/gap-analysis/{id}` | Retrieve a saved analysis |
| `GET` | `/api/gap-analysis/{id}/matrix` | Retrieve paper rows |
| `GET` | `/api/gap-analysis/{id}/evidence?gap_index=0` | Retrieve checked evidence for one gap |
| `POST` | `/api/gap-analysis/{id}/compare` | Compare at least two paper source IDs (JSON array) |
| `GET` | `/api/gap-analysis/{id}/export?format=csv` | Download the matrix as CSV |
| `GET` | `/api/gap-analysis/{id}/export?format=report` | Download the gap validation report as Markdown |
| `POST` | `/api/documents` | Upload a PDF (20 MB maximum); scanned pages use optional local Tesseract OCR |
| `GET` | `/api/documents` | List indexed PDFs |

## Testing and development

```powershell
.\.venv\Scripts\python.exe -m pytest backend/tests -q
.\.venv\Scripts\python.exe -m compileall backend
cd frontend
npm.cmd run lint
npm.cmd run build
```

The automated backend suite uses provider mocks for repeatable tests. Live smoke tests require Tavily network access and a running Ollama service. The gap-analysis endpoint makes a bounded local model request; with `llama3.2:1b` on CPU it can take noticeably longer than a mocked test.

## Current limitations

- Tavily search can return relevant research pages, but the application cannot guarantee every result is peer reviewed or that upstream metadata is complete.
- OCR requires a local Tesseract installation and language data; it is optional and is only invoked for pages that appear image-scanned.
- A small local model may leave matrix fields blank when it cannot provide a verifiable quote; this is deliberate to avoid fabricated facts.
- Gap candidates are limited to explicit evidence returned in the current search and indexed PDF passages. Search absence does not show that a gap is novel.
- CSV export is supported; XLSX export is not.
- Progress is approximate and is not streamed from the backend. Concurrent jobs, accounts, authentication, and production deployment controls are not implemented.
- Existing Chroma data created with a different embedding dimension may require re-indexing before it can be queried with the configured embedding model.

Research history, documents, and gap analyses are stored in `data/research.db`; vectors are stored in `data/chroma/`. Override these paths with `RESEARCH_DB_PATH` and `CHROMA_PATH`.
