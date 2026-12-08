import json
import re
from typing import Callable, List, Optional, Tuple

from openai import OpenAI

from .config import (
    DEFAULT_TOP_K,
    get_openrouter_api_key,
    get_openrouter_base_url,
    get_openrouter_model,
)
from .controls import DEFAULT_AUDIT_CONTROL_IDS, get_control, route_control
from .errors import (
    DocumentNotFoundError,
    LLMConfigurationError,
    LLMResponseError,
)
from .grounding import verify_evidence
from .models import (
    AuditResponse,
    AuditSummary,
    ChunkUsed,
    ComplianceStatus,
    LLMAssessmentOutput,
    QueryResponse,
    RetrievalMetadata,
)
from .store import PolicyVectorStore, get_vector_store


def get_llm_client() -> OpenAI:
    """Create an OpenRouter-backed OpenAI client, failing cleanly if key is absent."""
    api_key = get_openrouter_api_key()
    if not api_key:
        raise LLMConfigurationError(
            "OPENROUTER_API_KEY is not configured. Add it to .env or your environment."
        )
    return OpenAI(
        api_key=api_key,
        base_url=get_openrouter_base_url(),
    )


def retrieve_relevant_chunks(
    question: str,
    file_id: str,
    k: int = DEFAULT_TOP_K,
    control_id: Optional[str] = None,
    store: Optional[PolicyVectorStore] = None,
) -> Tuple[List[dict], Optional[dict], str]:
    """Deterministically route control scope and retrieve document-isolated chunks."""
    control, routing_method = route_control(
        question, explicit_control_id=control_id
    )

    composite_parts = [question.strip()]
    if control:
        composite_parts.append(f"{control['id']} {control['title']}")
        if control.get("description"):
            composite_parts.append(control["description"])
        if control.get("key_requirements"):
            composite_parts.append(" ".join(control["key_requirements"]))
    composite_query = " ".join(part for part in composite_parts if part)

    target_store = store or get_vector_store()
    chunks = target_store.query_document(
        file_id=file_id, query_text=composite_query, k=k
    )
    return chunks, control, routing_method


def build_prompt(
    question: str,
    chunks: List[dict],
    control: Optional[dict] = None,
) -> str:
    """Construct a strict JSON-output prompt grounded in retrieved policy chunks."""
    context_blocks = []
    for chunk in chunks:
        header = f"[chunk_id={chunk['chunk_id']} | page={chunk.get('page')}]"
        context_blocks.append(f"{header}\n{chunk['text']}")
    context_text = "\n\n---\n\n".join(context_blocks)

    control_section = ""
    if control:
        reqs = "\n".join(
            f"- {req}" for req in control.get("key_requirements", [])
        )
        control_section = (
            f"Target ISO/IEC 27001:2022 Control: {control['id']} - {control['title']}\n"
            f"Description: {control['description']}\n"
            f"Key Requirements:\n{reqs}\n"
        )

    return f"""You are an ISO/IEC 27001:2022 compliance auditor.
Assess the Question strictly using ONLY the Retrieved Policy Context below.

Rules:
1. Base every claim strictly on the Retrieved Policy Context. Do NOT invent or extrapolate policy text.
2. Every quote in "evidence" MUST be an exact verbatim substring copied from one of the context chunks, along with its exact "chunk_id" and integer "page".
3. If the context does not clearly address the question or control, set "compliance_status" to "insufficient_evidence" and leave "evidence" empty.
4. Valid values for "compliance_status": "compliant", "partially_compliant", "non_compliant", "insufficient_evidence".
5. Respond ONLY with a valid JSON object matching this schema (no markdown, no extra commentary):
{{
  "compliance_status": "compliant | partially_compliant | non_compliant | insufficient_evidence",
  "summary": "1-3 concise sentences explaining the assessment.",
  "evidence": [
    {{
      "quote": "exact verbatim substring from context",
      "chunk_id": "chunk_id from header",
      "page": 1
    }}
  ],
  "missing_items": ["specific requirement gap if applicable"]
}}

Question:
{question}

{control_section}
Retrieved Policy Context:
{context_text}
"""


def parse_llm_json(raw_text: str) -> LLMAssessmentOutput:
    """Extract and validate JSON assessment output from raw LLM text."""
    if not raw_text or not raw_text.strip():
        raise LLMResponseError("LLM returned an empty response.")

    cleaned = raw_text.strip()
    # Strip optional markdown code fences
    fence_match = re.search(
        r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE
    )
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end != -1 and end > start:
            cleaned = cleaned[start : end + 1]

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LLMResponseError(f"LLM output is not valid JSON: {exc}") from exc

    try:
        return LLMAssessmentOutput.model_validate(payload)
    except Exception as exc:
        raise LLMResponseError(
            f"LLM JSON failed schema validation: {exc}"
        ) from exc


def call_llm(prompt: str, model: Optional[str] = None) -> str:
    """Invoke OpenRouter chat completion requesting JSON output."""
    client = get_llm_client()
    target_model = model or get_openrouter_model()
    messages = [
        {
            "role": "system",
            "content": "You are a strict ISO/IEC 27001:2022 compliance auditor that outputs only valid JSON.",
        },
        {"role": "user", "content": prompt},
    ]

    try:
        response = client.chat.completions.create(
            model=target_model,
            messages=messages,
            temperature=0.0,
            response_format={"type": "json_object"},
        )
    except Exception as exc:
        # Some OpenRouter models reject response_format; retry without it
        msg = str(exc).lower()
        if "response_format" in msg or "json_object" in msg:
            response = client.chat.completions.create(
                model=target_model,
                messages=messages,
                temperature=0.0,
            )
        else:
            raise

    content = response.choices[0].message.content
    return content or ""


def _make_snippet(text: str, max_len: int = 240) -> str:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 3].rstrip() + "..."


def answer_question(
    file_id: str,
    question: str,
    control_id: Optional[str] = None,
    top_k: int = DEFAULT_TOP_K,
    store: Optional[PolicyVectorStore] = None,
    llm_fn: Optional[Callable[[str], str]] = None,
) -> QueryResponse:
    """Run scoped retrieval, structured LLM evaluation, and deterministic grounding verification."""
    chunks, control, routing_method = retrieve_relevant_chunks(
        question=question,
        file_id=file_id,
        k=top_k,
        control_id=control_id,
        store=store,
    )

    prompt = build_prompt(question=question, chunks=chunks, control=control)
    raw_output = llm_fn(prompt) if llm_fn is not None else call_llm(prompt)
    parsed = parse_llm_json(raw_output)

    verified_evidence, grounding_check = verify_evidence(
        raw_evidence=parsed.evidence,
        retrieved_chunks=chunks,
        compliance_status=parsed.compliance_status,
    )

    chunks_used = [
        ChunkUsed(
            chunk_id=chunk["chunk_id"],
            page=chunk.get("page"),
            score=chunk.get("score"),
            snippet=_make_snippet(chunk["text"]),
        )
        for chunk in chunks
    ]

    retrieval_meta = RetrievalMetadata(
        file_id=file_id,
        detected_control_id=control["id"] if control else None,
        routing_method=routing_method,  # type: ignore[arg-type]
        top_k=top_k,
        chunks_retrieved=len(chunks),
    )

    return QueryResponse(
        file_id=file_id,
        control_id=control["id"] if control else None,
        control_title=control["title"] if control else None,
        compliance_status=parsed.compliance_status,
        summary=parsed.summary.strip(),
        evidence=verified_evidence,
        missing_items=parsed.missing_items,
        grounding_check=grounding_check,
        retrieval=retrieval_meta,
        chunks_used=chunks_used,
    )


def audit_document(
    file_id: str,
    control_ids: Optional[List[str]] = None,
    top_k: int = DEFAULT_TOP_K,
    store: Optional[PolicyVectorStore] = None,
    llm_fn: Optional[Callable[[str], str]] = None,
) -> AuditResponse:
    """Run a multi-control ISO 27001:2022 compliance audit on an ingested policy."""
    target_store = store or get_vector_store()
    if not target_store.document_exists(file_id):
        raise DocumentNotFoundError(file_id)

    raw_ids = control_ids if control_ids else DEFAULT_AUDIT_CONTROL_IDS
    resolved_controls = []
    for cid in raw_ids:
        ctrl = get_control(cid)
        if ctrl is None:
            raise ValueError(f"Unknown ISO 27001 control ID: {cid}")
        resolved_controls.append(ctrl)

    results: List[QueryResponse] = []
    for ctrl in resolved_controls:
        question = (
            f"Assess compliance with ISO 27001:2022 control {ctrl['id']} "
            f"({ctrl['title']}): {ctrl['description']}"
        )
        res = answer_question(
            file_id=file_id,
            question=question,
            control_id=ctrl["id"],
            top_k=top_k,
            store=target_store,
            llm_fn=llm_fn,
        )
        results.append(res)

    total = len(results)
    compliant = sum(
        1 for r in results if r.compliance_status == ComplianceStatus.COMPLIANT
    )
    partially = sum(
        1
        for r in results
        if r.compliance_status == ComplianceStatus.PARTIALLY_COMPLIANT
    )
    non_compliant = sum(
        1 for r in results if r.compliance_status == ComplianceStatus.NON_COMPLIANT
    )
    insufficient = sum(
        1
        for r in results
        if r.compliance_status == ComplianceStatus.INSUFFICIENT_EVIDENCE
    )
    grounded_controls = sum(1 for r in results if r.grounding_check.grounded)
    overall_rate = round(grounded_controls / total, 4) if total > 0 else 1.0

    summary = AuditSummary(
        total_controls=total,
        compliant=compliant,
        partially_compliant=partially,
        non_compliant=non_compliant,
        insufficient_evidence=insufficient,
        grounded_controls=grounded_controls,
        overall_grounding_rate=overall_rate,
    )
    return AuditResponse(file_id=file_id, summary=summary, results=results)
