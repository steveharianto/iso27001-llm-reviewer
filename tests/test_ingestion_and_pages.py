from pathlib import Path

from app.ingest import chunk_pages, extract_pages_from_pdf, sanitize_filename
from tests.conftest import build_sample_pdf


def test_multipage_pdf_preserves_one_indexed_pages(tmp_path: Path):
    pdf_bytes = build_sample_pdf(
        [
            "Page one covers Information Security Policy governance.",
            "Page two covers Human Resource screening and training.",
            "Page three covers Cryptography and TLS 1.3 key management.",
        ]
    )
    pdf_path = tmp_path / "multi.pdf"
    pdf_path.write_bytes(pdf_bytes)

    pages = extract_pages_from_pdf(pdf_path)
    assert [p for p, _ in pages] == [1, 2, 3]

    chunks = chunk_pages(pages, max_words=50, overlap_words=10)
    assert [meta["page"] for _, meta in chunks] == [1, 2, 3]


def test_chunk_overlap_preserves_boundary_context():
    words = [f"word{i}" for i in range(1, 56)]
    pages = [(1, " ".join(words))]

    chunks = chunk_pages(pages, max_words=25, overlap_words=5)
    assert len(chunks) == 3
    assert all(meta["page"] == 1 for _, meta in chunks)

    first_words = chunks[0][0].split()
    second_words = chunks[1][0].split()
    assert first_words[-5:] == second_words[:5]


def test_filename_sanitization_prevents_path_traversal(client, tmp_path: Path):
    pdf_bytes = build_sample_pdf(["Acceptable use policy for company endpoints."])

    resp = client.post(
        "/ingest",
        files={"file": ("../../Evil Policy (v2).PDF", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["file_id"] == "evil_policy_v2"
    assert data["filename"] == "evil_policy_v2.pdf"
    assert data["page_count"] == 1

    # Windows backslash traversal variant
    fid, safe_name = sanitize_filename(r"..\..\Windows\System32\Secret-Doc.pdf")
    assert fid == "secret-doc"
    assert safe_name == "secret-doc.pdf"


def test_rejects_non_pdf_and_invalid_magic_bytes(client):
    txt_resp = client.post(
        "/ingest",
        files={"file": ("notes.txt", b"hello world", "text/plain")},
    )
    assert txt_resp.status_code == 400

    fake_pdf_resp = client.post(
        "/ingest",
        files={"file": ("fake.pdf", b"not a real pdf binary", "application/pdf")},
    )
    assert fake_pdf_resp.status_code == 400


def test_reingest_replaces_chunks_and_document_lifecycle(client):
    v1_pdf = build_sample_pdf(["Version one single page policy text."])
    v2_pdf = build_sample_pdf(
        [
            "Version two page one security policy.",
            "Version two page two access control rules.",
        ]
    )

    r1 = client.post(
        "/ingest",
        files={"file": ("corporate_policy.pdf", v1_pdf, "application/pdf")},
    )
    assert r1.status_code == 200
    assert r1.json()["n_chunks"] == 1

    r2 = client.post(
        "/ingest",
        files={"file": ("corporate_policy.pdf", v2_pdf, "application/pdf")},
    )
    assert r2.status_code == 200
    assert r2.json()["n_chunks"] == 2
    assert r2.json()["page_count"] == 2

    docs_resp = client.get("/documents")
    assert docs_resp.status_code == 200
    docs_data = docs_resp.json()
    assert docs_data["total"] == 1
    assert docs_data["documents"][0]["file_id"] == "corporate_policy"
    assert docs_data["documents"][0]["pages"] == [1, 2]

    del_resp = client.delete("/documents/corporate_policy")
    assert del_resp.status_code == 200
    assert del_resp.json() == {"file_id": "corporate_policy", "deleted": True}

    del_again = client.delete("/documents/corporate_policy")
    assert del_again.status_code == 404
