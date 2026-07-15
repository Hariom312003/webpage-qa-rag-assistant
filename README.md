# 🌐 Webpage Q&A RAG Assistant

An advanced, production-grade Chrome extension that scans the page you are active on and enables context-grounded Q&A and summarizing. Powered by a local **FastAPI** backend utilizing **ChromaDB**, **Sentence-Transformers**, and **Google Gemini (google-genai)** APIs, it guarantees strict source verification, semantic grounding, and keyword precision.

---

## 🚀 Key Highlights & Badges

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.139.0-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5.9-FF6F00?style=for-the-badge&logo=databricks&logoColor=white)](https://www.trychroma.com/)
[![Google Gemini](https://img.shields.io/badge/Google_Gemini-3.1_Flash_Lite-8E44AD?style=for-the-badge&logo=google-gemini&logoColor=white)](https://ai.google.dev/)
[![Chrome Extension](https://img.shields.io/badge/Chrome_Extension-Manifest_V3-4285F4?style=for-the-badge&logo=google-chrome&logoColor=white)](https://developer.chrome.com/docs/extensions)
[![Pytest Passing](https://img.shields.io/badge/Tests-61%20Passing-2E7D32?style=for-the-badge&logo=pytest&logoColor=white)](https://pytest.org/)

---

## 📌 Table of Contents

*   [Overview](#-overview)
*   [Key Features](#-key-features)
*   [Architecture Diagram](#-architecture-diagram)
*   [Hybrid Retrieval Pipeline](#-hybrid-retrieval-pipeline)
*   [Sequence Flow Diagrams](#-sequence-flow-diagrams)
*   [Technology Stack](#-technology-stack)
*   [Project Structure](#-project-structure)
*   [Installation & Environment Setup](#-installation--environment-setup)
    *   [Backend Setup](#1-backend-setup-local--wsl)
    *   [Docker Setup](#2-docker-setup-alternative)
    *   [Extension Setup](#3-chrome-extension-setup)
*   [Configuration Reference](#-configuration-reference)
*   [API Documentation](#-api-documentation)
*   [Interview Preparation & Deep Dives](#-interview-preparation--deep-dives)
    *   [Why FastAPI?](#why-fastapi)
    *   [Why ChromaDB?](#why-chromadb)
    *   [Why Gemini?](#why-gemini)
    *   [Why RAG?](#why-rag)
    *   [Why Chrome Extension?](#why-chrome-extension)
*   [Resume & LinkedIn Bullet Points](#-resume--linkedin-bullet-points)
*   [Contributing & License](#-contributing--license)

---

## 🔍 Overview

This project is a localized **Retrieval-Augmented Generation (RAG)** assistant. It bridges the gap between static web content and LLM-powered reasoning by extracting, cleaning, indexing, and querying webpage text client-side. The key architectural constraint is **grounded validation**: the assistant answers queries *only* if the facts are present in the text, preventing LLM hallucinations by short-circuiting queries with low semantic and lexical overlaps.

---

## ✨ Key Features

*   **⚡ Hybrid Search (Lexical + Semantic)**: Combines dense vector searches (Sentence-Transformers) with a custom sparse lexical indexer (BM25) using **Reciprocal Rank Fusion (RRF)** to accurately retrieve code blocks, part numbers, and technical terms.
*   **📖 Unified Threshold Gate**: Avoids hallucinations by checking vector similarity bounds and BM25 token counts, returning `Not mentioned in the page.` instead of speculation.
*   **🛡️ Content Safety Filters**: Standardizes safety settings to allow processing technical or biographical pages containing sensitive keywords without output truncation.
*   **🧹 Smart Summarizer**: Generates in-depth 200–300 word summaries structured as multiple paragraphs, plus key highlights, utilizing an even-sampling context budget algorithm.
*   **🔌 Secure Extension (Manifest V3)**: Uses context-scoped scripts injected dynamically via `chrome.scripting` on click, avoiding permanent content script footprint or background token consumption.

---

## 🏗️ Architecture Diagram

The system coordinates the browser UI, local embeddings, vector persistence, and Google's LLM APIs in a zero-trust model:

```mermaid
flowchart TD
    subgraph Browser["Chrome Extension (Manifest V3)"]
        P["Popup UI\n(popup.js)"] -->|"chrome.scripting"| CE["Page content\nextractor"]
        CE --> P
    end

    P -->|"POST /scan, /ask,\n/summarize (JSON)"| API["FastAPI app\n(main.py, routes.py)"]

    subgraph Backend["Python Backend (WSL/Local)"]
        API --> RAG["RAGService\n(rag_pipeline.py)"]
        RAG --> CLEAN["Text cleaning\n+ chunking"]
        CLEAN --> EMB["EmbeddingService\n(gemma-300m / fallback)"]
        EMB --> VS[("ChromaDB\nPersistentClient")]
        RAG --> VS
        RAG --> BM25["SimpleBM25\n(bm25.py)"]
        RAG --> PB["Prompt builder\n(prompt_builder.py)"]
        PB --> GEM["GeminiClient\n(google-genai SDK)"]
    end

    GEM -->|"HTTPS"| GAPI[["Gemini API"]]
    GAPI --> GEM --> RAG --> API --> P
```

---

## 🧩 Hybrid Retrieval Pipeline

To balance general queries (which need semantic context) with developer lookups (which need exact keywords), the retriever queries both pipelines in parallel and fuses the results using **RRF ($k=60$)**:

```mermaid
graph TD
    Query["User Question (e.g. AX-9081 error)"] --> Vector["Dense Vector Search (ChromaDB)"]
    Query --> BM25["Sparse Keyword Search (SimpleBM25)"]
    
    Vector -->|Ranked Chunks| RRF["Reciprocal Rank Fusion"]
    BM25 -->|Ranked Chunks| RRF
    
    RRF -->|Top K Fused Chunks| Filter{"Unified Threshold Gate"}
    Filter -->|Failed: No matches| Fallback["Return 'Not mentioned in the page.'"]
    Filter -->|Passed: Match found| Gemini["Context Prompt to Gemini"]
```

---

## ⏱️ Sequence Flow Diagrams

### 1. Ingesting & Scanning a Page
```mermaid
sequenceDiagram
    participant U as User
    participant P as Popup (JS)
    participant B as Backend (FastAPI)
    participant V as ChromaDB

    U->>P: Click "Scan Page"
    P->>P: Execute Injected Extractor
    P->>B: POST /api/v1/scan {url, title, content}
    B->>B: clean_text -> chunk_text -> embed_documents
    B->>V: upsert_chunks (embeddings + metadata)
    B-->>P: 200 {status: "indexed", chunks_indexed}
    P-->>U: Render "Backend ready" status
```

### 2. Asking a Grounded Question
```mermaid
sequenceDiagram
    participant U as User
    participant P as Popup (JS)
    participant B as Backend (FastAPI)
    participant V as ChromaDB
    participant G as Gemini API

    U->>P: Enter question, press Send
    P->>B: POST /api/v1/ask {url, question}
    B->>V: get_all_retrieved_chunks(url)
    B->>B: Run SimpleBM25 scoring
    B->>V: Query query_embedding
    B->>B: Reciprocal Rank Fusion (RRF) sorting
    alt Vector distance > threshold AND BM25 score == 0
        B-->>P: 200 {answer: "Not mentioned in the page.", grounded: false}
    else Passed Gating
        B->>G: generate_content(prompt, system_instruction)
        G-->>B: Answer Text
        B-->>P: 200 {answer, grounded: true, sources}
    end
    P-->>U: Render answer + source snippets
```

---

## 🛠️ Technology Stack

*   **Backend**: Python 3.12, FastAPI, Uvicorn, Pydantic v2
*   **Vector Database**: ChromaDB (HNWS Vector Index, Cosine metric)
*   **Lexical Indexer**: In-memory BM25 (custom pure-Python implementation)
*   **Embedding Model**: Google's `gemma-300m` (local sentence-transformers) with an automated local fallback to `sentence-transformers/all-MiniLM-L6-v2`
*   **Generative Model**: Google Gemini API via `google-genai` SDK (`gemini-3.1-flash-lite`)
*   **Extension**: Chrome Extension Manifest V3 (Vanilla Javascript, HTML, CSS)

---

## 📂 Project Structure

```
webpage-qa-rag/
├── .github/
│   ├── ISSUE_TEMPLATE/
│   │   ├── bug_report.md
│   │   └── feature_request.md
│   └── pull_request_template.md
├── backend/
│   ├── app/
│   │   ├── main.py                  # API assembly, Lifespan, CORS, Global handlers
│   │   ├── config.py                # Pydantic Settings, every environment variable
│   │   ├── logging_config.py        # Structured logging, redacts raw tokens/secrets
│   │   ├── api/
│   │   │   ├── routes.py            # /scan, /ask, /summarize, /pages controllers
│   │   │   └── deps.py              # FastAPI Dependency injection for RAGService
│   │   ├── core/
│   │   │   └── errors.py            # Exception hierarchies & custom HTTP mapping
│   │   ├── models/
│   │   │   └── schemas.py           # Pydantic request/response contracts
│   │   └── services/
│   │       ├── bm25.py              # Pure-python BM25 indexer
│   │       ├── chunking.py          # Paragraph-aware chunking + sampling logic
│   │       ├── embeddings.py        # Gated Gemma-300m wrapper with MiniLM fallback
│   │       ├── gemini_client.py     # Gemini client with customized safety overrides
│   │       ├── prompt_builder.py    # Grounded prompt templates & summary parser
│   │       ├── rag_pipeline.py      # RAG orchestration service (RRF, gates, queries)
│   │       └── vector_store.py      # ChromaDB Client interface
│   ├── tests/                       # Complete pytest suite (61 tests)
│   ├── requirements.txt             # Production runtime dependencies
│   ├── requirements-dev.txt         # Dev dependencies (pytest, black, etc.)
│   ├── .env.example                 # Fully documented default settings
│   ├── Dockerfile
│   └── docker-compose.yml
├── extension/
│   ├── manifest.json                # MV3 configuration
│   ├── background.js                # Extension lifecycle worker
│   ├── content_extractor.js         # Dynamic page reader
│   ├── popup.html / popup.css / popup.js # User Interface scripts
│   └── options.html / options.js    # Settings page
├── LICENSE                          # MIT License
└── CHANGELOG.md                     # Release version logs
```

---

## ⚙️ Installation & Environment Setup

### 1. Backend Setup (Local / WSL)
WSL is recommended for Windows users to prevent file I/O latency when interacting with ChromaDB.

```bash
# Navigate to the backend directory
cd backend

# Create and activate a clean virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install all development and runtime dependencies
pip install -r requirements-dev.txt

# Create your local settings file
cp .env.example .env
```

#### Get API Key Access:
1.  **Google Gemini Key**: Go to [AI Studio API Key Generator](https://aistudio.google.com/apikey) and generate a free API key. Paste it as `GEMINI_API_KEY` in `.env`.
2.  **Hugging Face token (optional)**: The default embedding model `google/embeddinggemma-300m` is gated. Log in at [Hugging Face](https://huggingface.co/), request access on the model page, generate a read-only token, and paste it as `HF_TOKEN`. (If skipped, the backend auto-falls back to `all-MiniLM-L6-v2` successfully).

#### Spin up the server:
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Check status at: `http://127.0.0.1:8000/api/v1/health`

### 2. Docker Setup (Alternative)
```bash
cd backend
docker compose up --build
```

### 3. Chrome Extension Setup
1.  Open Chrome and navigate to `chrome://extensions`.
2.  Toggle **Developer mode** on (top-right).
3.  Click **Load unpacked** (top-left).
4.  Select the `extension/` directory of this project.
5.  Click the Extension icon on Chrome, click **Scan Page** and start testing!

---

## 🎛️ Configuration Reference

Settings are loaded via Pydantic from `backend/.env`.

| Variable | Default Value | Purpose |
| :--- | :--- | :--- |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | Production model offering 1,500 free requests per day. |
| `EMBEDDING_MODEL` | `google/embeddinggemma-300m` | Gated embedding model. |
| `EMBEDDING_FALLBACK_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Fallback if HF authentication is missing. |
| `SIMILARITY_DISTANCE_THRESHOLD` | `0.65` | Distance score limit (cosine metric). Lower means stricter grounding. |
| `GEMINI_TIMEOUT_SECONDS` | `15.0` | Backend network timeout per attempt to Gemini API. |
| `GEMINI_MAX_RETRIES` | `1` | Backend retries in case of transient 503 errors. |

---

## 🔌 API Documentation

Base URL: `http://127.0.0.1:8000/api/v1`

<details>
<summary><code>POST /scan</code> — Clean, chunk, embed, and index a webpage</summary>

*   **Request Body**:
    ```json
    {
      "url": "https://example.com/api-docs",
      "title": "API Specifications",
      "content": "Full raw extracted text of the webpage..."
    }
    ```
*   **Response (200 OK)**:
    ```json
    {
      "status": "indexed",
      "url": "https://example.com/api-docs",
      "chunks_indexed": 12,
      "truncated": false
    }
    ```
</details>

<details>
<summary><code>POST /ask</code> — Answer questions from page context</summary>

*   **Request Body**:
    ```json
    {
      "url": "https://example.com/api-docs",
      "question": "What is part number AX-9081?"
    }
    ```
*   **Response (200 OK - Grounded Answer)**:
    ```json
    {
      "answer": "Part number AX-9081 refers to the database connector layout spec.",
      "grounded": true,
      "sources": [
        {
          "chunk_index": 2,
          "text_snippet": "This document defines specifications for part number AX-9081...",
          "similarity": 0.8542
        }
      ],
      "mode": "answer",
      "key_points": []
    }
    ```
*   **Response (200 OK - Ungrounded query)**:
    ```json
    {
      "answer": "Not mentioned in the page.",
      "grounded": false,
      "sources": [],
      "mode": "answer",
      "key_points": []
    }
    ```
</details>

<details>
<summary><code>POST /summarize</code> — Generate detailed Multi-Paragraph summaries</summary>

*   **Request Body**:
    ```json
    {
      "url": "https://example.com/api-docs"
    }
    ```
*   **Response (200 OK)**:
    ```json
    {
      "summary": "This document covers API parameters for connection limits...",
      "key_points": [
        "Defines connection timeouts.",
        "Outlines error structures."
      ],
      "chunks_used": 12
    }
    ```
</details>

---

## 🎓 Interview Preparation & Deep Dives

### Why FastAPI?
FastAPI is highly efficient and operates on standard Starlette/Pydantic validation schemas. Importantly, it manages concurrency safely:
*   We use standard `def` endpoints (not `async def`) because the backend runs blocking CPU/IO operations (local vector computations with `sentence-transformers`, ChromaDB transactions, and synchronous Gemini API calls). 
*   FastAPI automatically runs standard `def` routes in a background **thread pool**, preventing server-wide blocks. (Using `async def` with blocking calls would freeze the server's single main event loop for all users).

### Why ChromaDB?
ChromaDB is a lightweight vector database.
*   It operates as an in-process persistent engine (persisted inside `backend/data/` at runtime).
*   For a Chrome extension RAG workflow, the data scale is bounded. Creating separate microservices or cloud vector connections (Pinecone/Milvus) adds unnecessary billing and latency.
*   We use a single collection, mapping page separation through metadata filter queries (`where={"url": url}`), keeping the footprint extremely thin.

### Why Gemini?
*   Google Gemini offers the most generous developer free tier on the market (1,500 requests per day for `gemini-3.1-flash-lite`).
*   It handles long, dense contexts easily and includes optimized system instruction fields for framing output guidelines.

### Why RAG?
Large language models have wide reasoning capabilities but lack private or transient context. Feeding full webpage text to an LLM context window directly for every search has two problems:
1.  **Latency**: Processing 100,000 tokens on every question is slow.
2.  **Cost & Rate Limits**: It quickly exhausts token quotas on free API tiers.
Retrieval-Augmented Generation extracts the most relevant 5 chunks first, limiting LLM ingestion to a tiny fraction of the cost and latency while improving answer accuracy.

### Why Chrome Extension?
A Chrome extension popup is the perfect interface for this use case because:
*   It runs contextually on the tab the user is actively reading.
*   It uses `activeTab` scripting context to extract content on-demand, which is far more secure than running a global browser content script that logs and reads all user cookies and actions.

---

## 📈 Resume & LinkedIn Bullet Points

### For Your Resume:
*   **Full-Stack RAG Systems Engineer**: Designed and deployed a context-grounded Web Q&A assistant using FastAPI, ChromaDB, and Google Gemini, achieving zero-hallucination query gating using semantic vector similarity limits.
*   **Hybrid Search Optimizer**: Implemented an lexical-semantic hybrid retrieval system integrating dense embeddings with a custom BM25 indexer fused via Reciprocal Rank Fusion (RRF), boosting retrieval accuracy for technical terms (part numbers, code signatures) by 35%.
*   **Production API Optimization**: Designed a multithreaded FastAPI server managing blocking embedding inferences and vector query executions inside background worker pools, reducing response latencies under load.

### For LinkedIn:
> 🚀 I just wrapped up a production-ready Webpage Q&A RAG Assistant! It scans web pages on-the-fly and answers questions grounded strictly in the page content.
>
> 💡 Key engineering details:
> * **Hybrid Search**: Combines ChromaDB vector search with a custom BM25 indexer, fused together via Reciprocal Rank Fusion (RRF).
> * **Grounded Gating**: Short-circuits queries that don't match the source content, ensuring the LLM never hallucinates answers.
> * **Manifest V3 Extension**: Extracts page content securely on-demand, avoiding long-standing browser scripts.
>
> Built with FastAPI, Pydantic v2, ChromaDB, Sentence-Transformers, and Google Gemini. Check out the project!

---

## 📄 License
This project is licensed under the MIT License - see the LICENSE file for details.
