# End-to-End RAG Document Q&A System

A production-minded Retrieval-Augmented Generation (RAG) portfolio project that ingests documents, chunks and embeds their text, retrieves relevant passages with FAISS, and generates grounded answers with source citations.

**Stack:** Python · LangChain · Groq / OpenAI · FastEmbed · FAISS · FastAPI · Docker

## Features

- PDF, TXT, and Markdown ingestion with page-aware PDF metadata
- Recursive-character and token-based splitting with configurable size and overlap
- OpenAI or local FastEmbed embeddings with a deterministic offline demo provider
- Groq or OpenAI answer generation through a shared provider interface
- Cosine-similarity retrieval using normalized FAISS `IndexFlatIP` vectors
- Persistent per-document FAISS indexes and JSON metadata
- Grounded answer generation with passage citations and a relevance threshold
- Retrieval-only endpoint for evaluating search independently from generation
- Responsive browser workspace plus auto-generated OpenAPI documentation
- Upload validation, duplicate detection, structured errors, and secret-safe configuration
- Unit, service, persistence, and API tests that never call OpenAI

## Architecture

```text
Browser / API client
        |
        v
FastAPI routes
        |
        +--> Ingestion --> Text cleaning --> LangChain splitters
        |                                      |
        |                                      v
        |                              Embedding provider
        |                                      |
        |                                      v
        +----------------------------- FAISS vector store
                                               |
                                               v
                                      Top-k cosine retrieval
                                               |
                                               v
                                    Grounded prompt + citations
                                               |
                                               v
                                      Answer provider
```

The application keeps ingestion, chunking, storage, retrieval, and generation separate. Providers are injected, which makes the pipeline testable without network access and allows the deployment mode to be selected through configuration.

## Quick start in demo mode

Demo mode requires no API key. It uses deterministic hashed embeddings and returns a clearly labeled extract from the best matching passage. It demonstrates the complete workflow but is not a substitute for semantic embeddings or LLM generation.

### Windows PowerShell

From the project directory:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
copy .env.example .env
notepad .env
```

Set these values in `.env`:

```dotenv
APP_MODE=demo
```

Start the API:

```powershell
uvicorn app.main:app --reload
```

Open:

- Browser workspace: http://127.0.0.1:8000/
- API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
# Set APP_MODE=demo in .env
uvicorn app.main:app --reload
```

## Groq mode (recommended for a Groq API key)

Groq mode uses `llama-3.3-70b-versatile` for real LLM answers and local FastEmbed embeddings, so you do not need an OpenAI key. Set the following in your local `.env`:

```dotenv
APP_MODE=groq
GROQ_API_KEY=your_new_groq_key_here
GROQ_MODEL=openai/gpt-oss-20b
LOCAL_EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
LOCAL_MODEL_CACHE=./data/models
```

Restart the application. The first document upload downloads the local embedding model and may take a few minutes; later uploads reuse `data/models`. Groq model availability can change, so check the [current Groq model list](https://console.groq.com/docs/models) if you receive a model-not-found error.

Never paste API keys into the browser, source code, screenshots, commits, or chat messages. If a key is exposed, revoke it and generate a replacement.

## OpenAI mode

Set the following in your local `.env`:

```dotenv
APP_MODE=openai
OPENAI_API_KEY=your_key_here
EMBEDDING_MODEL=text-embedding-3-small
ANSWER_MODEL=gpt-4o-mini
```

Restart the application after changing environment settings. API usage is billed by your provider. Never commit `.env` or paste your API key into source files, issues, screenshots, or documentation.

Indexes are model-specific. If you change the embedding model or switch between demo and OpenAI mode, delete the generated `data/` directory and upload the documents again.

## Run with Docker

Create `.env` from `.env.example` and choose either `demo` or `openai` mode, then run:

```bash
docker compose up --build
```

The browser workspace is available at http://127.0.0.1:8000/. Generated indexes persist in `./data`, which is excluded from Git.

Stop the stack:

```bash
docker compose down
```

## API examples

### Upload and index a document

```bash
curl -X POST http://127.0.0.1:8000/api/documents \
  -F "file=@sample.pdf" \
  -F "splitter=recursive_character" \
  -F "chunk_size=1000" \
  -F "chunk_overlap=150"
```

The response includes a `document_id` and indexing metadata.

### List documents

```bash
curl http://127.0.0.1:8000/api/documents
```

### Inspect semantic retrieval

```bash
curl -X POST http://127.0.0.1:8000/api/search \
  -H "Content-Type: application/json" \
  -d '{"document_id":"DOCUMENT_ID","query":"What is retrieval augmented generation?","top_k":4}'
```

### Ask a grounded question

```bash
curl -X POST http://127.0.0.1:8000/api/ask \
  -H "Content-Type: application/json" \
  -d '{"document_id":"DOCUMENT_ID","question":"How does RAG reduce hallucination?","top_k":4}'
```

Answers include `citations`, matched chunks, similarity scores, provider mode, and model name. If no passage passes `MIN_SIMILARITY`, generation is skipped and the API returns a safe no-answer response.

### Delete a document

```bash
curl -X DELETE http://127.0.0.1:8000/api/documents/DOCUMENT_ID
```

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `APP_MODE` | `demo` | `demo`, `groq`, or `openai` |
| `OPENAI_API_KEY` | empty | Required only in OpenAI mode |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | OpenAI embedding model |
| `ANSWER_MODEL` | `gpt-4o-mini` | OpenAI chat model |
| `GROQ_API_KEY` | empty | Required only in Groq mode |
| `GROQ_MODEL` | `llama-3.3-70b-versatile` | Groq chat model |
| `LOCAL_EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | Local FastEmbed model for Groq mode |
| `LOCAL_MODEL_CACHE` | `./data/models` | Local embedding model cache |
| `OPENAI_TIMEOUT` | `60` | Hosted provider timeout in seconds |
| `CHUNK_SIZE` | `1000` | Default characters or tokens per chunk |
| `CHUNK_OVERLAP` | `150` | Default overlap between chunks |
| `TOP_K` | `4` | Default number of retrieved passages |
| `MIN_SIMILARITY` | `0.15` | Minimum cosine score for answer generation |
| `MAX_UPLOAD_MB` | `10` | Maximum upload size |
| `DATA_DIR` | `./data` | Persistent index directory |

Chunk size is interpreted as characters by the recursive-character splitter and as model tokens by the token splitter.

## Testing and quality checks

```bash
ruff check .
pytest
```

The test suite covers:

- Text cleanup, PDF parsing, and path-safe filename handling
- Both chunking strategies and overlap validation
- Cosine ranking, duplicate detection, deletion, and index reloads
- Prompt grounding, citation mapping, relevance thresholds, and provider failures
- Complete API workflows, input limits, validation, and persistence across restarts

GitHub Actions runs Ruff and pytest on Python 3.12 and 3.13 and builds the Docker image.

## Project structure

```text
app/
  api.py                     HTTP routes and upload handling
  config.py                  Typed environment configuration
  main.py                    App factory, lifespan, and error handlers
  schemas.py                 Request and response models
  providers/                 OpenAI and deterministic demo providers
  services/ingestion.py      Document loading and cleaning
  services/chunking.py       LangChain splitting strategies
  services/vector_store.py   FAISS indexing, search, and persistence
  services/rag.py            Retrieval orchestration and grounded prompts
  static/                    Browser workspace
tests/                       Automated test suite
```

## Design decisions

- **Cosine similarity:** vectors are L2-normalized before insertion into `IndexFlatIP`, so inner product equals cosine similarity.
- **No pickle:** document metadata and chunks are stored as JSON. Only the FAISS binary index is stored in its native format.
- **Provider injection:** tests avoid external API calls; runtime modes use deterministic demo providers, Groq with local embeddings, or OpenAI embeddings and generation.
- **Grounded prompting:** retrieved passages are explicitly marked as untrusted data, and the model is instructed to cite only supplied context.
- **Atomic persistence:** a completed index is moved into place from a staging directory.
- **Safe browser rendering:** API content is inserted with `textContent`, not raw HTML.

## Limitations and next steps

- This is a single-user application without authentication or per-user isolation.
- PDF parsing works best on digitally generated PDFs; scanned PDFs need OCR.
- The demo provider is lexical and extractive, not a true semantic model. Groq mode uses local semantic embeddings and a hosted LLM.
- Groq mode downloads the FastEmbed model on first use and requires internet access for both the model download and Groq inference.
- Retrieval quality should be evaluated on a labeled dataset before production use.
- Future improvements include OCR, hybrid BM25/vector search, reranking, evaluation dashboards, background jobs, and a managed vector database.

## Publishing to GitHub

Review the files, choose an appropriate license for your intended use, and then run:

```bash
git init -b main
git add .
git commit -m "Build end-to-end RAG document Q&A system"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPOSITORY.git
git push -u origin main
```

Before pushing, confirm that `.env`, `data/`, virtual environments, and caches are not tracked:

```bash
git status
git check-ignore .env data
```
