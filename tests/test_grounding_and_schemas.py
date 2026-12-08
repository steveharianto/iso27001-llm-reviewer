from unittest.mock import patch

from app.grounding import verify_evidence
from app.models import ComplianceStatus, LLMEvidenceQuote, MatchType
from tests.conftest import build_sample_pdf


def test_grounding_verifier_exact_normalized_and_ungrounded():
    retrieved_chunks = [
        {
            "chunk_id": "policy_p2_c1",
            "page": 2,
            "text": "All production databases shall use AES-256 encryption at rest and rotate keys annually.",
        }
    ]
    raw_evidence = [
        # Exact match, but LLM claimed wrong page 1 -> verifier must correct to page 2
        LLMEvidenceQuote(
            quote="All production databases shall use AES-256 encryption at rest",
            chunk_id="policy_p2_c1",
            page=1,
        ),
        # Normalized match (smart quotes + extra whitespace + case difference)
        LLMEvidenceQuote(
            quote="\u201crotate   keys annually.\u201d",
            chunk_id=None,
            page=2,
        ),
        # Fabricated quote
        LLMEvidenceQuote(
            quote="Quantum-resistant lattice signatures are mandatory on all endpoints.",
            chunk_id="policy_p2_c1",
            page=2,
        ),
    ]

    items, gc = verify_evidence(
        raw_evidence=raw_evidence,
        retrieved_chunks=retrieved_chunks,
        compliance_status=ComplianceStatus.PARTIALLY_COMPLIANT,
    )

    assert len(items) == 3
    assert items[0].verified is True
    assert items[0].match_type == MatchType.EXACT
    assert items[0].page == 2
    assert items[0].chunk_id == "policy_p2_c1"

    assert items[1].verified is True
    assert items[1].match_type == MatchType.NORMALIZED
    assert items[1].page == 2

    assert items[2].verified is False
    assert items[2].match_type == MatchType.UNGROUNDED
    assert items[2].chunk_id is None
    assert items[2].page is None

    assert gc.grounded is False
    assert gc.total_quotes == 3
    assert gc.verified_quotes == 2
    assert gc.verification_rate == round(2 / 3, 4)
    assert gc.ungrounded_quotes == [
        "Quantum-resistant lattice signatures are mandatory on all endpoints."
    ]
    assert any("Corrected page citation" in w for w in gc.warnings)


def test_compliant_without_quotes_fails_grounding_check():
    items, gc = verify_evidence(
        raw_evidence=[],
        retrieved_chunks=[{"chunk_id": "doc_p1_c0", "page": 1, "text": "Some text."}],
        compliance_status=ComplianceStatus.COMPLIANT,
    )
    assert items == []
    assert gc.grounded is False
    assert gc.warnings


def test_missing_openrouter_key_returns_503_while_non_llm_endpoints_work(client, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.setattr("app.config.OPENROUTER_API_KEY", None)

    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["llm_configured"] is False

    pdf_bytes = build_sample_pdf(["Information security policy approved by CISO."])
    ingest = client.post(
        "/ingest",
        files={"file": ("policy.pdf", pdf_bytes, "application/pdf")},
    )
    assert ingest.status_code == 200

    query_resp = client.post(
        "/query",
        json={"file_id": "policy", "question": "Check A.5.1 policy approval"},
    )
    assert query_resp.status_code == 503


def test_end_to_end_query_and_audit_schemas(client):
    pdf_bytes = build_sample_pdf(
        [
            "Information Security Policy A.5.1 is approved by management and reviewed annually.",
            "Access control A.8.5 requires MFA for all cloud and administrative logins.",
        ]
    )
    ingest = client.post(
        "/ingest",
        files={"file": ("sec_policy.pdf", pdf_bytes, "application/pdf")},
    )
    assert ingest.status_code == 200

    def fake_llm(prompt: str) -> str:
        if "Target ISO/IEC 27001:2022 Control: A.5.1" in prompt:
            return (
                "```json\n"
                '{"compliance_status": "compliant", '
                '"summary": "Management approves and reviews the policy annually.", '
                '"evidence": [{"quote": "Information Security Policy A.5.1 is approved by management and reviewed annually.", '
                '"chunk_id": "sec_policy_p1_c0", "page": 1}], '
                '"missing_items": []}'
                "\n```"
            )
        return (
            '{"compliance_status": "insufficient_evidence", '
            '"summary": "No evidence found for this control.", '
            '"evidence": [], '
            '"missing_items": ["Control requirements not addressed in policy."]}'
        )

    with patch("app.rag.call_llm", side_effect=fake_llm):
        q_resp = client.post(
            "/query",
            json={
                "file_id": "sec_policy",
                "question": "Does this cover A.5.1 management approval?",
            },
        )
        assert q_resp.status_code == 200
        q_data = q_resp.json()
        assert q_data["control_id"] == "A.5.1"
        assert q_data["compliance_status"] == "compliant"
        assert q_data["grounding_check"]["grounded"] is True
        assert q_data["evidence"][0]["verified"] is True
        assert q_data["evidence"][0]["page"] == 1
        assert q_data["retrieval"]["routing_method"] == "regex_id"

        audit_resp = client.post(
            "/audit",
            json={
                "file_id": "sec_policy",
                "control_ids": ["A.5.1", "A.8.24"],
            },
        )
        assert audit_resp.status_code == 200
        audit_data = audit_resp.json()
        assert audit_data["summary"]["total_controls"] == 2
        assert audit_data["summary"]["compliant"] == 1
        assert audit_data["summary"]["insufficient_evidence"] == 1
        assert audit_data["summary"]["grounded_controls"] == 2
        assert audit_data["summary"]["overall_grounding_rate"] == 1.0
