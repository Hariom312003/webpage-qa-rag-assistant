# Webpage Q&A Assistant

A Chrome extension that answers questions about the page you are reading, using that page's text, and shows the passages it used. A local FastAPI backend does the retrieval and calls Gemini.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## What it does

- **Scan** the current page: its text is extracted on click, chunked, embedded and indexed locally
- **Ask** questions and get answers with source snippets
- **Summarise** the page into paragraphs and key points
- Replies `Not mentioned in the page.` when the page does not cover the question

## How it works

```mermaid
flowchart TD
    P[Extension popup] -->|extract text on click| E[Page content]
    E -->|POST /scan| C[Clean and chunk]
    C --> M[Embed<br/>EmbeddingGemma or MiniLM]
    M --> V[(ChromaDB)]
    P -->|POST /ask| Q[Question]
    Q --> D[Vector search]
    Q --> K[BM25 keyword search]
    V --> D
    V --> K
    D --> F[Reciprocal Rank Fusion]
    K --> F
    F --> G{Anything relevant?}
    G -->|no| N[Not mentioned in the page]
    G -->|yes| L[Gemini, told to use<br/>only these passages]
    L --> A[Answer + sources]
```

Vector search catches meaning, BM25 catches exact strings such as part numbers and function names, and Reciprocal Rank Fusion (k = 60) combines the two rankings.

The relevance check applies to the primary model (EmbeddingGemma). With the MiniLM fallback every question goes to Gemini, because MiniLM distances do not tell answerable questions from unrelated ones.

## Key decisions

- **On-demand extraction.** The extension uses `activeTab` and `chrome.scripting`, so it reads a page only when you ask it to.
- **Plain `def` endpoints.** Embedding, ChromaDB and Gemini calls block, so FastAPI runs them in its thread pool instead of on the event loop.
- **Local embeddings.** Pages are embedded and stored on your machine. Gemini receives the question with the retrieved passages or, for a summary, text sampled from the page.

## Tech stack

Python, FastAPI, Pydantic, ChromaDB, Sentence-Transformers, BM25 (own implementation), Google Gemini (`google-genai`), Chrome Extension Manifest V3, Docker.

## Setup

You need Python 3.11 or newer, Chrome, and a [Gemini API key](https://aistudio.google.com/apikey).

### 1. Backend

```bash
git clone https://github.com/Hariom312003/webpage-qa-rag-assistant.git
cd webpage-qa-rag-assistant/backend

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

cp .env.example .env               # add GEMINI_API_KEY
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Check it at http://127.0.0.1:8000/api/v1/health.

With Docker, from `backend/`: `cp .env.example .env`, add your key, then `docker compose up --build`.

### 2. Extension

1. Open `chrome://extensions` and turn on **Developer mode**.
2. Choose **Load unpacked** and select the `extension/` folder.
3. Open any article, click the extension, then **Scan Page**.

### Getting a Hugging Face token

Optional. The default embedding model, `google/embeddinggemma-300m`, is gated: accept its licence on [Hugging Face](https://huggingface.co/google/embeddinggemma-300m), create a read token and set it as `HF_TOKEN`. Without it the backend falls back to `all-MiniLM-L6-v2`.

## Configuration

Set these in `backend/.env` (see [`.env.example`](backend/.env.example) for all of them):

| Variable | Default | Purpose |
| --- | --- | --- |
| `GEMINI_API_KEY` | none | Needed to answer and summarise |
| `GEMINI_MODEL` | `gemini-3.1-flash-lite` | Generation model |
| `HF_TOKEN` | none | Access to the gated embedding model |
| `TOP_K` | `5` | Passages sent to the model |
| `SIMILARITY_DISTANCE_THRESHOLD` | `0.65` | Cosine distance limit for the relevance check |
| `SIMILARITY_DISTANCE_THRESHOLD_FALLBACK` | `2.0` | The same limit for the MiniLM fallback model; 2.0 skips nothing |

## API

Base path `/api/v1`. Interactive docs are at `http://127.0.0.1:8000/docs`.

| Method and path | Body or query | Returns |
| --- | --- | --- |
| `POST /scan` | `url`, `title`, `content` | Number of chunks indexed |
| `POST /ask` | `url`, `question` | `answer`, `grounded`, `sources` |
| `POST /summarize` | `url` | `summary`, `key_points` |
| `DELETE /pages` | `?url=` | Removes a page's index |
| `GET /health` | | Model and key status |

## Tests

```bash
cd backend
pytest
```

## Security

The backend listens on `127.0.0.1` by default, and the Compose file publishes the port on loopback only. API keys stay in `backend/.env`, which is ignored by Git. There is no authentication, so do not expose the backend to a network.

## Troubleshooting

- **Health says `degraded`:** the Gemini key is missing or the embedding model did not load.
- **Warning about the embedding model:** see [Getting a Hugging Face token](#getting-a-hugging-face-token). The fallback model works without one.
- **Too many "Not mentioned in the page" replies:** raise `SIMILARITY_DISTANCE_THRESHOLD` slightly.

## Future improvements

- Ignore common words in the keyword check. At present they can count as matches, so off-topic questions often reach the model, which is then relied on to reply that the page does not cover them.
- Measure retrieval and answer quality on a labelled set of pages.
- Use a shared Chroma server if the backend ever serves more than one user.

## Licence

[MIT](LICENSE). Contributions: see [CONTRIBUTING](CONTRIBUTING.md) and the [Code of Conduct](CODE_OF_CONDUCT.md).

**Author:** [Hariom Gupta](https://github.com/Hariom312003)
