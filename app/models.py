from enum import Enum
from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class ComplianceStatus(str, Enum):
    COMPLIANT = "compliant"
    PARTIALLY_COMPLIANT = "partially_compliant"
    NON_COMPLIANT = "non_compliant"
    INSUFFICIENT_EVIDENCE = "insufficient_evidence"


class MatchType(str, Enum):
    EXACT = "exact"
    NORMALIZED = "normalized"
    UNGROUNDED = "ungrounded"


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    llm_configured: bool
    model: str


class IngestResponse(BaseModel):
    file_id: str
    filename: str
    n_chunks: int
    page_count: int


class DocumentSummary(BaseModel):
    file_id: str
    filename: str
    n_chunks: int
    page_count: int
    pages: List[int]


class DocumentListResponse(BaseModel):
    documents: List[DocumentSummary]
    total: int


class DeleteDocumentResponse(BaseModel):
    file_id: str
    deleted: bool


class ControlInfo(BaseModel):
    id: str
    theme: str
    theme_name: str
    is_theme: bool
    title: str
    description: str
    key_requirements: List[str] = Field(default_factory=list)


class ControlListResponse(BaseModel):
    controls: List[ControlInfo]
    total: int


class QueryRequest(BaseModel):
    file_id: str
    question: str
    control_id: Optional[str] = None
    top_k: int = Field(default=5, ge=1, le=20)


class LLMEvidenceQuote(BaseModel):
    quote: str
    chunk_id: Optional[str] = None
    page: Optional[int] = None


class LLMAssessmentOutput(BaseModel):
    compliance_status: ComplianceStatus
    summary: str
    evidence: List[LLMEvidenceQuote] = Field(default_factory=list)
    missing_items: List[str] = Field(default_factory=list)


class EvidenceItem(BaseModel):
    quote: str
    chunk_id: Optional[str] = None
    page: Optional[int] = None
    verified: bool
    match_type: MatchType


class GroundingCheck(BaseModel):
    grounded: bool
    total_quotes: int
    verified_quotes: int
    ungrounded_quotes: List[str] = Field(default_factory=list)
    verification_rate: float
    warnings: List[str] = Field(default_factory=list)


class RetrievalMetadata(BaseModel):
    file_id: str
    detected_control_id: Optional[str] = None
    routing_method: Literal["explicit", "regex_id", "keyword", "unscoped"]
    top_k: int
    chunks_retrieved: int


class ChunkUsed(BaseModel):
    chunk_id: str
    page: Optional[int] = None
    score: Optional[float] = None
    snippet: str


class QueryResponse(BaseModel):
    file_id: str
    control_id: Optional[str] = None
    control_title: Optional[str] = None
    compliance_status: ComplianceStatus
    summary: str
    evidence: List[EvidenceItem]
    missing_items: List[str]
    grounding_check: GroundingCheck
    retrieval: RetrievalMetadata
    chunks_used: List[ChunkUsed]


class AuditRequest(BaseModel):
    file_id: str
    control_ids: Optional[List[str]] = None
    top_k: int = Field(default=5, ge=1, le=20)


class AuditSummary(BaseModel):
    total_controls: int
    compliant: int
    partially_compliant: int
    non_compliant: int
    insufficient_evidence: int
    grounded_controls: int
    overall_grounding_rate: float


class AuditResponse(BaseModel):
    file_id: str
    summary: AuditSummary
    results: List[QueryResponse]
