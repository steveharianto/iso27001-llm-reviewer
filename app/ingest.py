from pathlib import Path
import re
from typing import List, Optional, Tuple

from pypdf import PdfReader

from .config import CHUNK_MAX_WORDS, CHUNK_OVERLAP_WORDS
from .errors import InvalidDocumentError
from .store import PolicyVectorStore, get_vector_store


def sanitize_filename(filename: str) -> Tuple[str, str]:
    """Strip path components and normalize an uploaded PDF filename to (file_id, safe_filename)."""
    if not filename or not filename.strip():
        raise InvalidDocumentError("Filename is required.")

    # Split on both POSIX and Windows separators to defeat path traversal.
    base_name = re.split(r"[\\/]", filename.strip())[-1]
    if not base_name.lower().endswith(".pdf"):
        raise InvalidDocumentError("Only PDF files are supported.")

    raw_stem = base_name[:-4]
    cleaned_stem = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_stem)
    cleaned_stem = re.sub(r"_+", "_", cleaned_stem).strip("_-").lower()

    if not cleaned_stem:
        raise InvalidDocumentError("Invalid PDF filename.")

    return cleaned_stem, f"{cleaned_stem}.pdf"


def validate_pdf_bytes(contents: bytes, max_bytes: int) -> None:
    """Validate uploaded PDF payload is non-empty, within size limits, and has a PDF header."""
    if not contents:
        raise InvalidDocumentError("Uploaded PDF file is empty.")
    if len(contents) > max_bytes:
        max_mb = max_bytes // (1024 * 1024)
        raise InvalidDocumentError(
            f"Uploaded file exceeds maximum allowed size of {max_mb} MB."
        )
    if b"%PDF-" not in contents[:1024]:
        raise InvalidDocumentError(
            "Uploaded file does not appear to be a valid PDF document."
        )


def extract_pages_from_pdf(path: Path) -> List[Tuple[int, str]]:
    """Extract text per page with 1-indexed page numbers."""
    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise InvalidDocumentError(f"Could not read PDF file: {exc}") from exc

    pages: List[Tuple[int, str]] = []
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception:
            raw_text = ""
        normalized = raw_text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if normalized:
            pages.append((page_num, normalized))

    if not pages:
        raise InvalidDocumentError(
            "PDF contains no extractable text (scanned/image-only PDFs are unsupported)."
        )
    return pages


def _split_long_paragraph(
    words: List[str], max_words: int, overlap_words: int
) -> List[List[str]]:
    step = max_words - overlap_words
    windows: List[List[str]] = []
    start = 0
    while start < len(words):
        window = words[start : start + max_words]
        windows.append(window)
        if start + max_words >= len(words):
            break
        start += step
    return windows


def chunk_pages(
    pages: List[Tuple[int, str]],
    max_words: int = CHUNK_MAX_WORDS,
    overlap_words: int = CHUNK_OVERLAP_WORDS,
) -> List[Tuple[str, dict]]:
    """Chunk page texts into overlapping word windows while preserving 1-indexed page numbers."""
    if max_words <= 0:
        raise ValueError("max_words must be positive.")
    if overlap_words < 0 or overlap_words >= max_words:
        raise ValueError("overlap_words must be >= 0 and < max_words.")

    chunks: List[Tuple[str, dict]] = []

    for page_num, page_text in pages:
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", page_text) if p.strip()]
        if not paragraphs:
            continue

        page_word_chunks: List[List[str]] = []
        current_words: List[str] = []

        for para in paragraphs:
            para_words = para.split()
            if not para_words:
                continue

            if len(para_words) > max_words:
                if current_words:
                    page_word_chunks.append(current_words)
                    carry = current_words[-overlap_words:] if overlap_words > 0 else []
                    combined = carry + para_words
                else:
                    combined = para_words

                windows = _split_long_paragraph(combined, max_words, overlap_words)
                page_word_chunks.extend(windows[:-1])
                current_words = windows[-1]
                continue

            if current_words and len(current_words) + len(para_words) > max_words:
                page_word_chunks.append(current_words)
                carry = current_words[-overlap_words:] if overlap_words > 0 else []
                # Ensure carry + para_words still fits within max_words
                if len(carry) + len(para_words) > max_words:
                    carry = carry[-(max_words - len(para_words)) :] if len(para_words) < max_words else []
                current_words = carry + para_words
            else:
                current_words.extend(para_words)

        if current_words:
            page_word_chunks.append(current_words)

        for page_chunk_idx, word_list in enumerate(page_word_chunks):
            text = " ".join(word_list).strip()
            if not text:
                continue
            meta = {
                "page": int(page_num),
                "chunk_index": len(chunks),
                "page_chunk_index": page_chunk_idx,
            }
            chunks.append((text, meta))

    return chunks


def ingest_pdf(
    file_path: Path,
    file_id: Optional[str] = None,
    filename: Optional[str] = None,
    store: Optional[PolicyVectorStore] = None,
    max_words: int = CHUNK_MAX_WORDS,
    overlap_words: int = CHUNK_OVERLAP_WORDS,
) -> dict:
    """Extract pages, build overlapping page-aware chunks, and index them in ChromaDB."""
    resolved_file_id = file_id or file_path.stem
    resolved_filename = filename or file_path.name

    pages = extract_pages_from_pdf(file_path)
    chunks = chunk_pages(
        pages, max_words=max_words, overlap_words=overlap_words
    )

    target_store = store or get_vector_store()
    n_chunks = target_store.upsert_document(
        file_id=resolved_file_id,
        filename=resolved_filename,
        chunks=chunks,
    )

    return {
        "file_id": resolved_file_id,
        "filename": resolved_filename,
        "n_chunks": n_chunks,
        "page_count": len(pages),
    }
