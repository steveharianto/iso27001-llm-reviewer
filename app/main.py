from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from .config import (
    MAX_UPLOAD_MB,
    SERVICE_NAME,
    SERVICE_VERSION,
    get_openrouter_api_key,
    get_openrouter_model,
    get_upload_dir,
)
from .controls import list_controls
from .errors import (
    DocumentNotFoundError,
    InvalidDocumentError,
    LLMConfigurationError,
    LLMResponseError,
)
from .ingest import ingest_pdf, sanitize_filename, validate_pdf_bytes
from .models import (
    AuditRequest,
    AuditResponse,
    ControlInfo,
    ControlListResponse,
    DeleteDocumentResponse,
    DocumentListResponse,
    DocumentSummary,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from .rag import answer_question, audit_document
from .store import get_vector_store

app = FastAPI(
    title="ISO 27001 LLM Reviewer",
    description="Document-isolated RAG pipeline with deterministic control routing and verifiable compliance schemas.",
    version=SERVICE_VERSION,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _resolve_safe_upload_path(upload_dir: Path, safe_filename: str) -> Path:
    upload_dir_resolved = upload_dir.resolve()
    target_path = (upload_dir_resolved / safe_filename).resolve()
    try:
        target_path.relative_to(upload_dir_resolved)
    except ValueError as exc:
        raise InvalidDocumentError("Invalid upload target path.") from exc
    return target_path


@app.get("/health", response_model=HealthResponse)
def health_check():
    return HealthResponse(
        status="ok",
        service=SERVICE_NAME,
        version=SERVICE_VERSION,
        llm_configured=bool(get_openrouter_api_key()),
        model=get_openrouter_model(),
    )


@app.post("/ingest", response_model=IngestResponse)
async def ingest_endpoint(file: UploadFile = File(...)):
    try:
        file_id, safe_filename = sanitize_filename(file.filename or "")
        contents = await file.read()
        validate_pdf_bytes(contents, max_bytes=MAX_UPLOAD_MB * 1024 * 1024)
    except InvalidDocumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    finally:
        await file.close()

    upload_dir = get_upload_dir()
    upload_dir.mkdir(parents=True, exist_ok=True)

    try:
        file_path = _resolve_safe_upload_path(upload_dir, safe_filename)
    except InvalidDocumentError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    with open(file_path, "wb") as f:
        f.write(contents)

    try:
        result = ingest_pdf(
            file_path=file_path,
            file_id=file_id,
            filename=safe_filename,
        )
    except InvalidDocumentError as exc:
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        file_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {exc}") from exc

    return IngestResponse(**result)


@app.get("/documents", response_model=DocumentListResponse)
def list_documents_endpoint():
    docs = [DocumentSummary(**doc) for doc in get_vector_store().list_documents()]
    return DocumentListResponse(documents=docs, total=len(docs))


@app.delete("/documents/{file_id}", response_model=DeleteDocumentResponse)
def delete_document_endpoint(file_id: str):
    clean_id = file_id.strip()
    if not clean_id:
        raise HTTPException(status_code=400, detail="file_id is required.")

    store = get_vector_store()
    deleted = store.delete_document(clean_id)
    if not deleted:
        raise HTTPException(
            status_code=404, detail=f"Document '{clean_id}' not found."
        )

    upload_dir = get_upload_dir().resolve()
    if "/" not in clean_id and "\\" not in clean_id and ".." not in clean_id:
        candidate = (upload_dir / f"{clean_id}.pdf").resolve()
        try:
            candidate.relative_to(upload_dir)
            if candidate.exists():
                candidate.unlink()
        except ValueError:
            pass

    return DeleteDocumentResponse(file_id=clean_id, deleted=True)


@app.get("/controls", response_model=ControlListResponse)
def list_controls_endpoint(
    theme: Optional[str] = Query(default=None, description="Filter by theme e.g. A.5"),
    include_themes: bool = Query(default=True),
):
    raw_controls = list_controls(theme=theme, include_themes=include_themes)
    controls = [
        ControlInfo(
            id=c["id"],
            theme=c["theme"],
            theme_name=c["theme_name"],
            is_theme=c.get("is_theme", False),
            title=c["title"],
            description=c["description"],
            key_requirements=c.get("key_requirements", []),
        )
        for c in raw_controls
    ]
    return ControlListResponse(controls=controls, total=len(controls))


@app.post("/query", response_model=QueryResponse)
def query_endpoint(payload: QueryRequest):
    file_id = payload.file_id.strip()
    question = payload.question.strip()

    if not file_id or not question:
        raise HTTPException(
            status_code=400, detail="file_id and question are required."
        )

    try:
        return answer_question(
            file_id=file_id,
            question=question,
            control_id=payload.control_id,
            top_k=payload.top_k,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMResponseError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}") from exc


@app.post("/audit", response_model=AuditResponse)
def audit_endpoint(payload: AuditRequest):
    file_id = payload.file_id.strip()
    if not file_id:
        raise HTTPException(status_code=400, detail="file_id is required.")

    try:
        return audit_document(
            file_id=file_id,
            control_ids=payload.control_ids,
            top_k=payload.top_k,
        )
    except DocumentNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except LLMResponseError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Audit failed: {exc}") from exc
