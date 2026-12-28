# ISO 27001 LLM Reviewer

Production-grade Retrieval-Augmented Generation (RAG) service for ISO/IEC 27001:2022 policy compliance auditing with **strict per-document isolation**, **deterministic Annex A control routing**, **page-accurate citations**, and **automated grounding verification**.

---

## Demo Preview

**Workbench:** auto-selected policy strip, control override, preset prompts, and single-click review or 8-control audit.

![ISO 27001 Reviewer workbench](docs/demo-workbench.png)

**Assessment Result (`A.8.5`):** structured compliance verdict, grounding verification stamp, summary, and missing gaps.

![ISO 27001 Reviewer A.8.5 assessment result](docs/demo-review.png)

---

## Highlights

- **Zero Cross-Document Leakage:** Every ChromaDB query enforces explicit `where={"file_id": ...}` metadata filtering, pre-validates document existence (returning HTTP `404` when missing), and applies a defensive post-filter before passing chunks to the LLM.
- **Unified Embedding Pipeline:** Ingestion (`SentenceTransformerEmbedder.embed_texts`) and retrieval (`SentenceTransformerEmbedder.embed_query`) share the exact same normalized `sentence-transformers/all-MiniLM-L6-v2` vector space via `query_embeddings`.
- **Page-Preserving Chunking with Overlap:** PDFs are extracted page-by-page with 1-indexed `page` numbers and split into overlapping word windows (`CHUNK_MAX_WORDS=220`, `CHUNK_OVERLAP_WORDS=40`) so citations remain traceable to exact pages and `chunk_id`s.
- **Deterministic ISO/IEC 27001:2022 Control Routing:** Covers all 4 Annex A themes (`A.5`–`A.8`) and 93 controls (`A.5.1`–`A.8.34`) in [data/iso27001_controls.yaml](data/iso27001_controls.yaml), resolving control scope deterministically via explicit ID → regex ID extraction → boundary-matched keywords → unscoped fallback.
- **Auditable Schemas & Grounding Verification:** FastAPI endpoints return strict Pydantic schemas (`compliance_status`, `evidence`, `missing_items`, `grounding_check`, `retrieval` metadata). A deterministic post-check verifies every LLM quote against retrieved chunks (exact and normalized matching), binds authoritative `chunk_id`/`page` citations, and flags ungrounded claims.

---

## Architecture

```mermaid
flowchart LR
    PDF["Policy PDF Upload"] --> Sanitize["Filename Sanitizer & PDF Validator"]
    Sanitize --> Extract["Page-by-Page Extractor (1-indexed)"]
    Extract --> Chunk["Overlapping Chunker (page + chunk_id)"]
    Chunk --> Embed["SentenceTransformer Embedder"]
    Embed --> Chroma["ChromaDB (file_id metadata)"]

    Query["POST /query or /audit"] --> Route["Deterministic ISO 27001:2022 Router"]
    Route --> ScopeCheck{"file_id exists?"}
    ScopeCheck -- No --> HTTP404["404 Not Found"]
    ScopeCheck -- Yes --> QueryEmbed["Same Embedder (query_embeddings)"]
    QueryEmbed --> FilteredSearch["ChromaDB Filtered Search (where file_id)"]
    FilteredSearch --> LLM["OpenRouter LLM (Strict JSON Schema)"]
    LLM --> Verifier["Deterministic Grounding Verifier"]
    Verifier --> Response["Auditable QueryResponse / AuditResponse"]
```

---

## Project Structure

```text
iso27001-llm-reviewer/
  app/
    __init__.py
    config.py         # Environment-driven configuration & paths
    controls.py       # ISO/IEC 27001:2022 catalog loader & deterministic router
    errors.py         # Domain exceptions mapped to clean HTTP status codes
    grounding.py      # Deterministic quote & citation verification
    ingest.py         # Path-safe PDF validation, 1-indexed page extraction, chunking
    main.py           # FastAPI application & endpoints
    models.py         # Strict Pydantic request/response schemas
    rag.py            # Scoped retrieval, structured prompting, audit orchestration
    store.py          # Unified embedder + document-scoped ChromaDB vector store
  data/
    iso27001_controls.yaml
    sample_policies/
      example_policy.pdf
  demo/
    index.html        # Tailwind single-page review & multi-control audit UI
  tests/
    conftest.py
    test_controls_routing.py
    test_grounding_and_schemas.py
    test_ingestion_and_pages.py
    test_isolation_and_retrieval.py
  .env.example
  .dockerignore
  .gitignore
  Dockerfile
  requirements.txt
  README.md
```

---

## Quickstart

### 1. Local Setup

```bash
git clone https://github.com/steveharianto/iso27001-llm-reviewer.git
cd iso27001-llm-reviewer

python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 2. Configure Environment

Copy `.env.example` to `.env` and set your OpenRouter API key and preferred model:

```bash
cp .env.example .env
```

```env
OPENROUTER_API_KEY=sk-or-v1-your-key-here
OPENROUTER_MODEL=openrouter/free
```

### 3. Run the API & Demo UI

```bash
uvicorn app.main:app --reload
```

- API & OpenAPI docs: `http://127.0.0.1:8000/docs`
- Demo UI: open `demo/index.html` in your browser

### 4. Run with Docker

```bash
docker build -t iso27001-llm-reviewer .
docker run --rm -p 8000:8000 --env-file .env iso27001-llm-reviewer
```

---

## API Endpoints

| Method | Path | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | Service health, configured model, and LLM key status |
| `POST` | `/ingest` | Sanitize filename, validate PDF, extract 1-indexed pages, and index chunks |
| `GET` | `/documents` | List all ingested policies with chunk and page counts |
| `DELETE` | `/documents/{file_id}` | Remove a policy's chunks from ChromaDB and delete uploaded PDF |
| `GET` | `/controls` | List ISO/IEC 27001:2022 Annex A controls (supports `?theme=A.8&include_themes=false`) |
| `POST` | `/query` | Run a scoped compliance query with structured JSON output and grounding check |
| `POST` | `/audit` | Run a multi-control compliance audit (defaults to 8 core Annex A controls) |

### Example `POST /query`

```bash
curl -X POST "http://127.0.0.1:8000/query" \
  -H "Content-Type: application/json" \
  -d '{
    "file_id": "example_policy",
    "question": "What does this policy require for A.8.24 cryptography and key management?"
  }'
```

Sample response:

```json
{
  "file_id": "example_policy",
  "control_id": "A.8.24",
  "control_title": "Use of cryptography",
  "compliance_status": "partially_compliant",
  "summary": "The policy mandates encryption at rest and in transit, but does not specify key rotation intervals.",
  "evidence": [
    {
      "quote": "Sensitive data must be encrypted using AES-256 at rest and TLS 1.2 or higher in transit.",
      "chunk_id": "example_policy_p4_c8",
      "page": 4,
      "verified": true,
      "match_type": "exact"
    }
  ],
  "missing_items": [
    "Explicit cryptographic key rotation and revocation schedule"
  ],
  "grounding_check": {
    "grounded": true,
    "total_quotes": 1,
    "verified_quotes": 1,
    "ungrounded_quotes": [],
    "verification_rate": 1.0,
    "warnings": []
  },
  "retrieval": {
    "file_id": "example_policy",
    "detected_control_id": "A.8.24",
    "routing_method": "regex_id",
    "top_k": 5,
    "chunks_retrieved": 5
  },
  "chunks_used": [
    {
      "chunk_id": "example_policy_p4_c8",
      "page": 4,
      "score": 0.7842,
      "snippet": "Sensitive data must be encrypted using AES-256 at rest and TLS 1.2 or higher in transit..."
    }
  ]
}
```

### Example `POST /audit`

```bash
curl -X POST "http://127.0.0.1:8000/audit" \
  -H "Content-Type: application/json" \
  -d '{
    "file_id": "example_policy",
    "control_ids": ["A.5.1", "A.5.15", "A.6.3", "A.8.5", "A.8.24"]
  }'
```

---

## Running Tests

The test suite runs **completely offline** using a deterministic token-hash embedder, an ephemeral ChromaDB client, and mocked LLM calls (no `OPENROUTER_API_KEY` required):

```bash
pytest -v
```

Covered test scenarios:
- Cross-document isolation (zero leakage across multiple ingested PDFs + `404` on unknown `file_id`)
- Unified `embed_texts` / `embed_query` execution path
- 1-indexed page preservation, chunk overlap, path-traversal filename sanitization, and re-ingestion replacement
- Full 97-entry ISO/IEC 27001:2022 Annex A catalog & deterministic routing (`explicit`, `regex_id`, `keyword`, `unscoped`)
- Grounding verification (exact/normalized quote matching, page citation correction, flagging fabricated quotes, and `503` when `OPENROUTER_API_KEY` is missing)
