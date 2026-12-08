import re
from typing import List, Optional, Tuple

from .models import (
    ComplianceStatus,
    EvidenceItem,
    GroundingCheck,
    LLMEvidenceQuote,
    MatchType,
)

_MIN_NORMALIZED_LEN = 8


def normalize_text(text: str) -> str:
    """Normalize punctuation, hyphenation, quotes, and whitespace for deterministic matching."""
    if not text:
        return ""
    s = (
        text.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
    )
    # Rejoin line-break hyphenation if present
    s = re.sub(r"-\s+", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = s.strip("\"'`")
    return s.lower().strip()


def _strip_outer_quotes(text: str) -> str:
    cleaned = text.strip()
    while len(cleaned) >= 2 and (
        (cleaned[0] == '"' and cleaned[-1] == '"')
        or (cleaned[0] == "'" and cleaned[-1] == "'")
        or (cleaned[0] == "\u201c" and cleaned[-1] == "\u201d")
    ):
        cleaned = cleaned[1:-1].strip()
    return cleaned


def _ordered_candidate_chunks(
    claimed_chunk_id: Optional[str], retrieved_chunks: List[dict]
) -> List[dict]:
    if not claimed_chunk_id:
        return retrieved_chunks
    preferred = [c for c in retrieved_chunks if c.get("chunk_id") == claimed_chunk_id]
    others = [c for c in retrieved_chunks if c.get("chunk_id") != claimed_chunk_id]
    return preferred + others


def verify_evidence(
    raw_evidence: List[LLMEvidenceQuote],
    retrieved_chunks: List[dict],
    compliance_status: ComplianceStatus,
) -> Tuple[List[EvidenceItem], GroundingCheck]:
    """Deterministically verify LLM-quoted evidence against retrieved chunks."""
    verified_items: List[EvidenceItem] = []
    ungrounded_quotes: List[str] = []
    warnings: List[str] = []

    normalized_chunks = [
        (chunk, normalize_text(chunk.get("text", "")))
        for chunk in retrieved_chunks
    ]

    for raw in raw_evidence:
        cleaned_quote = _strip_outer_quotes(raw.quote or "")
        if not cleaned_quote:
            continue

        ordered_chunks = _ordered_candidate_chunks(raw.chunk_id, retrieved_chunks)
        matched_chunk: Optional[dict] = None
        match_type = MatchType.UNGROUNDED

        # 1. Exact substring match
        for chunk in ordered_chunks:
            if cleaned_quote in chunk.get("text", ""):
                matched_chunk = chunk
                match_type = MatchType.EXACT
                break

        # 2. Normalized substring match
        if matched_chunk is None:
            norm_quote = normalize_text(cleaned_quote)
            if len(norm_quote) >= _MIN_NORMALIZED_LEN:
                # Respect claimed chunk priority first
                norm_map = {c.get("chunk_id"): n for c, n in normalized_chunks}
                for chunk in ordered_chunks:
                    norm_chunk = norm_map.get(chunk.get("chunk_id"), "")
                    if norm_quote in norm_chunk:
                        matched_chunk = chunk
                        match_type = MatchType.NORMALIZED
                        break

        if matched_chunk is not None:
            actual_chunk_id = matched_chunk.get("chunk_id")
            actual_page = matched_chunk.get("page")
            if raw.page is not None and actual_page is not None and raw.page != actual_page:
                warnings.append(
                    f"Corrected page citation for quote from page {raw.page} to page {actual_page}."
                )
            verified_items.append(
                EvidenceItem(
                    quote=cleaned_quote,
                    chunk_id=actual_chunk_id,
                    page=actual_page,
                    verified=True,
                    match_type=match_type,
                )
            )
        else:
            ungrounded_quotes.append(cleaned_quote)
            verified_items.append(
                EvidenceItem(
                    quote=cleaned_quote,
                    chunk_id=None,
                    page=None,
                    verified=False,
                    match_type=MatchType.UNGROUNDED,
                )
            )

    total_quotes = len(verified_items)
    verified_quotes = sum(1 for item in verified_items if item.verified)
    verification_rate = (
        1.0 if total_quotes == 0 else round(verified_quotes / total_quotes, 4)
    )
    grounded = len(ungrounded_quotes) == 0

    if (
        compliance_status
        in (ComplianceStatus.COMPLIANT, ComplianceStatus.PARTIALLY_COMPLIANT)
        and verified_quotes == 0
    ):
        warnings.append(
            "Compliance status claimed without verified evidence quotes."
        )
        grounded = False

    grounding_check = GroundingCheck(
        grounded=grounded,
        total_quotes=total_quotes,
        verified_quotes=verified_quotes,
        ungrounded_quotes=ungrounded_quotes,
        verification_rate=verification_rate,
        warnings=warnings,
    )
    return verified_items, grounding_check
