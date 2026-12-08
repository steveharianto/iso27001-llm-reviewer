from pathlib import Path
from unittest.mock import patch

from tests.conftest import build_sample_pdf


def test_cross_document_isolation_zero_leakage(client, isolated_store, hash_embedder):
    hr_pdf = build_sample_pdf(
        [
            "Employee Onboarding Policy. Background screening is mandatory before employment.",
            "Security awareness training must be completed annually by all personnel.",
        ]
    )
    crypto_pdf = build_sample_pdf(
        [
            "Cryptography Standard. All customer data at rest uses AES-256 encryption.",
            "TLS 1.3 is required for all external network communications and key rotation runs yearly.",
        ]
    )

    r1 = client.post(
        "/ingest",
        files={"file": ("hr_policy.pdf", hr_pdf, "application/pdf")},
    )
    r2 = client.post(
        "/ingest",
        files={"file": ("crypto_policy.pdf", crypto_pdf, "application/pdf")},
    )
    assert r1.status_code == 200
    assert r2.status_code == 200

    def fake_llm(prompt: str) -> str:
        # Ensure prompt itself contains zero leaked text from the other document
        if "AES-256" in prompt and "Background screening" in prompt:
            raise AssertionError("Cross-document leakage detected in LLM prompt!")
        if "Background screening" in prompt:
            return (
                '{"compliance_status": "compliant", '
                '"summary": "Screening and training are required.", '
                '"evidence": [{"quote": "Background screening is mandatory before employment.", '
                '"chunk_id": "hr_policy_p1_c0", "page": 1}], '
                '"missing_items": []}'
            )
        return (
            '{"compliance_status": "compliant", '
            '"summary": "AES-256 and TLS 1.3 are mandated.", '
            '"evidence": [{"quote": "All customer data at rest uses AES-256 encryption.", '
            '"chunk_id": "crypto_policy_p1_c0", "page": 1}], '
            '"missing_items": []}'
        )

    with patch("app.rag.call_llm", side_effect=fake_llm):
        hr_resp = client.post(
            "/query",
            json={
                "file_id": "hr_policy",
                "question": "Does the policy cover A.6.1 background screening?",
            },
        )
        crypto_resp = client.post(
            "/query",
            json={
                "file_id": "crypto_policy",
                "question": "What does the policy specify for A.8.24 cryptography?",
            },
        )

    assert hr_resp.status_code == 200
    assert crypto_resp.status_code == 200

    hr_data = hr_resp.json()
    crypto_data = crypto_resp.json()

    # Every chunk_id returned must strictly belong to the requested file_id
    assert all(c["chunk_id"].startswith("hr_policy_") for c in hr_data["chunks_used"])
    assert all("AES-256" not in c["snippet"] for c in hr_data["chunks_used"])

    assert all(
        c["chunk_id"].startswith("crypto_policy_") for c in crypto_data["chunks_used"]
    )
    assert all(
        "Background screening" not in c["snippet"] for c in crypto_data["chunks_used"]
    )

    # Confirm unified query embedding path was actually exercised
    assert hash_embedder.embed_texts_calls == 2
    assert hash_embedder.embed_query_calls == 2


def test_query_nonexistent_document_returns_404(client):
    with patch("app.rag.call_llm") as mock_llm:
        resp = client.post(
            "/query",
            json={
                "file_id": "does_not_exist",
                "question": "What about A.5.1 policies?",
            },
        )
    assert resp.status_code == 404
    mock_llm.assert_not_called()
