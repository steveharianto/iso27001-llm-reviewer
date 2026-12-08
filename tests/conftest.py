import hashlib
import math
import re
from pathlib import Path
from typing import List
from uuid import uuid4

import chromadb
from fastapi.testclient import TestClient
import pytest

from app.main import app
from app.store import PolicyVectorStore, set_vector_store


def _escape_pdf_text(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_sample_pdf(pages: List[str]) -> bytes:
    """Build a minimal valid multi-page PDF readable by pypdf without external deps."""
    objects: List[bytes] = []

    # 1: Catalog, 2: Pages, 3: Font
    page_ids = [4 + i * 2 for i in range(len(pages))]
    kids_str = " ".join(f"{pid} 0 R" for pid in page_ids)

    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(
        f"<< /Type /Pages /Kids [{kids_str}] /Count {len(pages)} >>".encode("ascii")
    )
    objects.append(
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"
    )

    for idx, page_text in enumerate(pages):
        page_obj_id = 4 + idx * 2
        content_obj_id = page_obj_id + 1
        lines = [line for line in page_text.splitlines()] or [""]
        commands = ["BT", "/F1 11 Tf", "72 740 Td", "14 TL"]
        for line_idx, line in enumerate(lines):
            escaped = _escape_pdf_text(line)
            if line_idx == 0:
                commands.append(f"({escaped}) Tj")
            else:
                commands.append(f"T* ({escaped}) Tj")
        commands.append("ET")
        stream_bytes = "\n".join(commands).encode("latin-1", errors="replace")

        page_dict = (
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_obj_id} 0 R >>"
        ).encode("ascii")
        content_dict = (
            f"<< /Length {len(stream_bytes)} >>\nstream\n".encode("ascii")
            + stream_bytes
            + b"\nendstream"
        )
        objects.append(page_dict)
        objects.append(content_dict)

    buf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(buf))
        buf.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        buf.extend(body)
        buf.extend(b"\nendobj\n")

    xref_pos = len(buf)
    buf.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    buf.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        buf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))

    buf.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(buf)


class HashEmbedder:
    """Deterministic offline token-hash embedder for fast unit and integration tests."""

    def __init__(self, dim: int = 64):
        self.dim = dim
        self.embed_texts_calls = 0
        self.embed_query_calls = 0

    def _encode(self, text: str) -> List[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        if not tokens:
            vec[0] = 1.0
            return vec
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        self.embed_texts_calls += 1
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        self.embed_query_calls += 1
        return self._encode(text)


@pytest.fixture
def hash_embedder() -> HashEmbedder:
    return HashEmbedder()


@pytest.fixture
def isolated_store(tmp_path: Path, hash_embedder: HashEmbedder, monkeypatch):
    upload_dir = tmp_path / "uploaded"
    upload_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("UPLOAD_DIR", str(upload_dir))

    client = chromadb.EphemeralClient()
    store = PolicyVectorStore(
        persist_directory=tmp_path / "chroma",
        collection_name=f"test_{uuid4().hex}",
        embedder=hash_embedder,
        client=client,
    )
    set_vector_store(store)
    yield store
    set_vector_store(None)


@pytest.fixture
def client(isolated_store: PolicyVectorStore) -> TestClient:
    return TestClient(app)
