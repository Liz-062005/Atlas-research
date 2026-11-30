import json
import os

import httpx
import pytest
from fastapi.testclient import TestClient
import pymupdf

from backend.main import app
from backend.main import load_project_environment
from backend.services import documents
from backend.services import research
from backend.services import ollama
from backend.services.research import _synthesize, _validate_report_evidence, _answer_from_documents, INSUFFICIENT_DOCUMENT_EVIDENCE
from backend.services.storage import get_research, initialize_storage, list_research
from backend.services.storage import get_gap_analysis
from backend.services.gap_analysis import run_gap_analysis, _select_research_excerpt, _model_json, _clean_paper, _title_metadata, compare_paper_records, _compare_matrix_gap_signals


def test_health_and_capability_state(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.db"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    with TestClient(app) as client:
        assert client.get("/health").json() == {"status": "ok"}
        assert client.get("/api/research").json() == {"items": []}
        assert client.get("/api/documents").json() == {"items": []}
        assert client.get("/api/config").json() == {
            "web_search": False,
            "tavily_configured": False,
            "llm": False,
            "pdf_ingestion": False,
            "ollama_configured": False,
            "ollama_available": False,
            "chat_model_available": False,
            "embedding_model_available": False,
        }


def test_ollama_status_checks_connectivity_and_configured_models(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("OPENAI_MODEL", "llama3.2:1b")
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "nomic-embed-text")
    monkeypatch.setattr(
        ollama.httpx, "get",
        lambda url, **kwargs: httpx.Response(200, json={
            "models": [{"name": "llama3.2:1b"}, {"name": "nomic-embed-text:latest"}],
        }, request=httpx.Request("GET", url)),
    )

    assert ollama.get_ollama_status() == {
        "ollama_configured": True,
        "ollama_available": True,
        "chat_model_available": True,
        "embedding_model_available": True,
    }


def test_ollama_status_reports_unreachable_service_and_missing_models(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://127.0.0.1:11434/v1")
    monkeypatch.setenv("OPENAI_MODEL", "missing-chat-model")
    monkeypatch.setenv("OPENAI_EMBEDDING_MODEL", "missing-embedding-model")
    monkeypatch.setattr(
        ollama.httpx, "get",
        lambda url, **kwargs: httpx.Response(
            200, json={"models": [{"name": "other-model"}]}, request=httpx.Request("GET", url)
        ),
    )

    status = ollama.get_ollama_status()
    assert status["ollama_available"] is True
    assert status["chat_model_available"] is False
    assert status["embedding_model_available"] is False

    monkeypatch.setattr(
        ollama.httpx, "get",
        lambda *args, **kwargs: (_ for _ in ()).throw(httpx.ConnectError("offline")),
    )
    status = ollama.get_ollama_status()
    assert status["ollama_configured"] is True
    assert status["ollama_available"] is False
    assert status["chat_model_available"] is False


def test_research_input_validation_and_missing_search_key(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.db"))
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    with TestClient(app) as client:
        assert client.post("/api/research", json={"topic": "x"}).status_code == 422
        response = client.post("/api/research", json={"topic": "A sufficiently long question"})
        assert response.status_code == 503
        assert "TAVILY_API_KEY" in response.json()["detail"]


def test_research_does_not_save_success_when_all_retrieval_is_empty(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.db"))
    monkeypatch.setattr(research, "_search", lambda *args, **kwargs: [])
    monkeypatch.setattr("backend.services.documents.retrieve_document_chunks", lambda *args, **kwargs: [])

    with TestClient(app) as client:
        response = client.post("/api/research", json={"topic": "A sufficiently detailed topic"})
        history = client.get("/api/research").json()["items"]

    assert response.status_code == 422
    assert "No relevant academic web sources" in response.json()["detail"]
    assert history == []


def test_pdf_upload_rejects_invalid_and_non_pdf(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.db"))
    with TestClient(app) as client:
        assert client.post("/api/documents", files={"file": ("notes.txt", b"text")}).status_code == 400
        response = client.post("/api/documents", files={"file": ("notes.pdf", b"not a PDF")})
        assert response.status_code == 422


def _image_pdf(*, text: str | None = None) -> bytes:
    pdf = pymupdf.open()
    page = pdf.new_page()
    if text:
        page.insert_text((72, 72), text)
    if not text:
        image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 64, 64), 0)
        page.insert_image(page.rect, pixmap=image)
    content = pdf.tobytes()
    pdf.close()
    return content


def test_scanned_pdf_ocr_reports_missing_tesseract_without_embedding(monkeypatch):
    monkeypatch.setattr(documents.shutil, "which", lambda _: None)
    monkeypatch.setattr(documents, "_embed", lambda _: pytest.fail("OCR availability is checked before embedding"))

    with pytest.raises(documents.OCRUnavailableError, match="Tesseract OCR is unavailable"):
        documents.ingest_pdf("scan.pdf", _image_pdf())


def test_scanned_pdf_ocr_indexes_text_and_preserves_page_citation(monkeypatch, tmp_path):
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "chroma"))
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.db"))
    initialize_storage()
    monkeypatch.setattr(documents.shutil, "which", lambda _: "tesseract")
    monkeypatch.setattr(documents, "_embed", lambda texts: [[0.1, 0.2, 0.3] for _ in texts])
    recognized_text = "OCR found payment fraud evidence on this scanned second page."
    ocr_page = object()
    original_get_text = pymupdf.Page.get_text
    monkeypatch.setattr(pymupdf.Page, "get_textpage_ocr", lambda self, **kwargs: ocr_page)

    def get_text(page, *args, **kwargs):
        if kwargs.get("textpage") is ocr_page:
            return recognized_text
        return original_get_text(page, *args, **kwargs)

    monkeypatch.setattr(pymupdf.Page, "get_text", get_text)
    pdf = pymupdf.open()
    pdf.new_page().insert_text((72, 72), "This selectable-text first page has enough characters to skip OCR.")
    image = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 64, 64), 0)
    pdf.new_page().insert_image(pymupdf.Rect(0, 0, 595, 842), pixmap=image)
    contents = pdf.tobytes()
    pdf.close()

    uploaded = documents.ingest_pdf("mixed.pdf", contents)
    matches = documents.retrieve_document_chunks("payment fraud evidence")

    assert uploaded["ocr_used"] is True
    assert uploaded["ocr_pages"] == [2]
    ocr_match = next(match for match in matches if "OCR found" in match["text"])
    assert ocr_match["page_start"] == 2
    assert ocr_match["ocr_used"] is True


def test_password_protected_pdf_is_rejected(monkeypatch):
    pdf = pymupdf.open()
    pdf.new_page().insert_text((72, 72), "Password-protected source text.")
    contents = pdf.tobytes(
        encryption=pymupdf.PDF_ENCRYPT_AES_256,
        owner_pw="owner",
        user_pw="user",
    )
    pdf.close()

    with pytest.raises(ValueError, match="password-protected"):
        documents.ingest_pdf("protected.pdf", contents)


def test_empty_pdf_is_rejected_with_readable_error():
    pdf = pymupdf.open()
    pdf.new_page()
    contents = pdf.tobytes()
    pdf.close()

    with pytest.raises(ValueError, match="No readable text was extracted"):
        documents.ingest_pdf("empty.pdf", contents)


def test_ocr_unavailable_is_a_clear_upload_service_error(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.db"))
    monkeypatch.setattr(documents.shutil, "which", lambda _: None)

    with TestClient(app) as client:
        response = client.post("/api/documents", files={"file": ("scan.pdf", _image_pdf())})

    assert response.status_code == 503
    assert "Tesseract OCR is unavailable" in response.json()["detail"]


def test_multiple_uploaded_pdfs_retrieve_distinct_document_references(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.db"))
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "chroma"))
    monkeypatch.setattr(documents, "_embed", lambda texts: [[float(index + 1), 0.1, 0.3] for index, _ in enumerate(texts)])

    pdfs = []
    for text in (
        "Card payment fraud research reports transaction anomaly evidence in the first source.",
        "Online payment fraud research reports transaction risk evidence in the second source.",
    ):
        pdf = pymupdf.open()
        pdf.new_page().insert_text((72, 72), text)
        pdfs.append(pdf.tobytes())
        pdf.close()

    with TestClient(app) as client:
        for index, content in enumerate(pdfs, start=1):
            uploaded = client.post(
                "/api/documents",
                files={"file": (f"study-{index}.pdf", content, "application/pdf")},
            )
            assert uploaded.status_code == 200
        matches = documents.retrieve_document_chunks("payment fraud transaction evidence", limit=8)

    assert {match["name"] for match in matches} == {"study-1.pdf", "study-2.pdf"}
    assert all(match["page_start"] == 1 for match in matches)


def test_pdf_upload_reports_missing_embedding_key(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.db"))
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "chroma"))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    pdf = pymupdf.open()
    pdf.new_page().insert_text((72, 72), "Text that needs embedding for retrieval.")
    contents = pdf.tobytes()
    pdf.close()

    with TestClient(app) as client:
        response = client.post("/api/documents", files={"file": ("notes.pdf", contents)})
    assert response.status_code == 503
    assert "OPENAI_API_KEY" in response.json()["detail"]


def test_pdf_extraction_chunking_and_semantic_retrieval(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.db"))
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "chroma"))
    initialize_storage()
    monkeypatch.setattr(documents, "_embed", lambda texts: [[0.1, 0.2, 0.3] for _ in texts])
    pdf = pymupdf.open()
    page = pdf.new_page()
    page.insert_text((72, 72), "Retrieval augmented generation finds relevant evidence from documents.")
    contents = pdf.tobytes()
    pdf.close()

    result = documents.ingest_pdf("research.pdf", contents)
    matches = documents.retrieve_document_chunks("relevant evidence")

    assert result["pages"] == 1
    assert result["chunks"] == 1
    assert matches[0]["name"] == "research.pdf"
    assert "relevant evidence" in matches[0]["text"]
    assert matches[0]["page_start"] == 1


def test_pdf_upload_api_indexes_document_for_analysis(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.db"))
    monkeypatch.setenv("CHROMA_PATH", str(tmp_path / "chroma"))
    monkeypatch.setattr(documents, "_embed", lambda texts: [[0.1, 0.2, 0.3] for _ in texts])
    pdf = pymupdf.open()
    pdf.new_page().insert_text((72, 72), "This uploaded study document describes payment fraud risk analysis and machine learning evidence.")
    contents = pdf.tobytes()
    pdf.close()

    with TestClient(app) as client:
        uploaded = client.post("/api/documents", files={"file": ("payment-study.pdf", contents, "application/pdf")})
        assert uploaded.status_code == 200
        assert client.get("/api/documents").json()["items"][0]["name"] == "payment-study.pdf"
        retrieved = documents.retrieve_document_chunks("payment fraud risk analysis")

    assert retrieved and retrieved[0]["name"] == "payment-study.pdf"
    assert "machine learning evidence" in retrieved[0]["text"]


def test_synthesis_removes_unknown_citation_ids(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    monkeypatch.setattr("backend.services.research._post_json", lambda *args, **kwargs: {
        "choices": [{"message": {"content": "Supported claim [S1]. Unsupported claim [S9]."}}]
    })

    report = _synthesize("Research question", [{"title": "Source", "url": "https://example.com", "excerpt": "Evidence"}], [])

    assert "[S1]" in report
    assert "[S9]" not in report


def test_research_workflow_preserves_source_and_history(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.db"))
    initialize_storage()
    monkeypatch.setattr(research, "_search", lambda topic: [{
        "title": "Original source", "url": "https://example.com/research", "excerpt": "Evidence extract",
    }])
    monkeypatch.setattr(research, "_synthesize", lambda *args: "Finding supported by evidence [S1].")
    monkeypatch.setattr("backend.services.documents.retrieve_document_chunks", lambda *args, **kwargs: [])

    item = research.run_research("A test research topic")

    assert item["sources"][0]["url"] == "https://example.com/research"
    assert item["sources"][0]["id"] == "S1"
    assert "[S1]" in item["report"] and item["sources"][0]["url"] == "https://example.com/research"
    assert get_research(item["id"])["report"] == item["report"]
    assert list_research()[0]["id"] == item["id"]


def test_research_api_persists_academic_retrieval_audit(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.db"))
    initialize_storage()
    source = {"title": "Explainable card fraud study", "url": "https://arxiv.org/abs/2401.12345", "excerpt": "Abstract and relevant research evidence.", "authors": [], "year": None, "relevance_class": "direct", "retention_reason": "Direct match from title and abstract."}
    audit = {"total_results_retrieved": 3, "queries": [{"query": "targeted academic query", "result_count": 3}], "directly_relevant_count": 1, "adjacent_count": 0, "rejected_count": 2, "rejected_results": [{"title": "Off-topic paper", "url": "https://example.org", "reason": "Topic mismatch."}]}
    monkeypatch.setattr(research, "_search", lambda topic: research.TavilySearchResults([source], audit))
    monkeypatch.setattr(research, "_synthesize", lambda *args: "Finding [S1].")
    monkeypatch.setattr(documents, "retrieve_document_chunks", lambda *args, **kwargs: [])

    with TestClient(app) as client:
        created = client.post("/api/research", json={"topic": "Explainable card fraud detection"})
        detail = client.get(f"/api/research/{created.json()['id']}").json()

    assert created.status_code == 200
    assert created.json()["retrieval_audit"]["directly_relevant_count"] == 1
    assert detail["retrieval_audit"]["rejected_results"][0]["reason"] == "Topic mismatch."
    assert detail["sources"][0]["relevance_class"] == "direct"


def test_document_answer_returns_only_exact_supported_passages(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    quote = "Among fraud detection sources, none report per-decision latency, cost, or calibration evidence."
    monkeypatch.setattr(research, "_post_json", lambda *args, **kwargs: {
        "choices": [{"message": {"content": json.dumps({"complete": True, "claims": [{"claim": "Fraud studies do not report deployment metrics.", "source_id": "D1", "quote": quote}]})}}]
    })

    result = _answer_from_documents("Which deployment metrics are absent from fraud detection studies?", [{
        "name": "fraud-paper.pdf", "page_start": 4, "page_end": 4, "distance": 0.2, "text": quote,
    }])

    assert result["evidence_status"] == "supported"
    assert f'"{quote}" [D1]' in result["answer"]
    assert "fraud-paper.pdf" == result["sources"][0]["name"]
    assert result["sources"][0]["page_start"] == 4
    assert result["sources"][0]["kind"] == "document"


def test_document_answer_marks_partial_and_omits_unsupported_claims(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    quote = "Fraud detection sources report no clean per-decision latency evidence."
    monkeypatch.setattr(research, "_post_json", lambda *args, **kwargs: {
        "choices": [{"message": {"content": json.dumps({"complete": False, "claims": [
            {"claim": "Latency evidence was missing for fraud detection.", "source_id": "D1", "quote": quote},
            {"claim": "Fraud detection achieved 99% accuracy.", "source_id": "D1", "quote": "Fraud detection sources report no clean per-decision latency evidence."},
        ]})}}]
    })

    result = _answer_from_documents("What is missing for fraud detection?", [{"name": "paper.pdf", "page_start": 2, "text": quote}])

    assert result["evidence_status"] == "partially_supported"
    assert "unsupported details were omitted" in result["answer"]
    assert "99%" not in result["answer"]
    assert f'"{quote}" [D1]' in result["answer"]


def test_document_answer_abstains_for_unrelated_question_without_calling_model(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setattr(research, "_post_json", lambda *args, **kwargs: pytest.fail("irrelevant passages must not be sent to the model"))

    result = _answer_from_documents("What was the patient's blood glucose level on day 30?", [{
        "name": "fraud-paper.pdf", "page_start": 4, "text": "Fraud detection sources report no clean per-decision latency, cost, or calibration evidence.", "distance": 0.4,
    }])

    assert result["evidence_status"] == "insufficient_evidence"
    assert result["answer"] == INSUFFICIENT_DOCUMENT_EVIDENCE
    assert result["sources"] == []


def test_document_answer_discards_unsupported_numerical_claim(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    quote = "Fraud detection sources report no clean accuracy or latency evidence."
    monkeypatch.setattr(research, "_post_json", lambda *args, **kwargs: {
        "choices": [{"message": {"content": json.dumps({"complete": True, "claims": [{"claim": "Fraud detection reached 99% accuracy.", "source_id": "D1", "quote": quote}]})}}]
    })

    result = _answer_from_documents("What accuracy evidence is reported for fraud detection?", [{"name": "paper.pdf", "page_start": 3, "text": quote}])

    assert result["evidence_status"] == "insufficient_evidence"
    assert "99%" not in result["answer"]
    assert result["answer"] == INSUFFICIENT_DOCUMENT_EVIDENCE


def test_document_answer_maps_pdf_line_wrap_back_to_original_excerpt(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    original = "Deployment decisions require la- tency and cost evidence."
    model_quote = "Deployment decisions require latency and cost evidence."
    monkeypatch.setattr(research, "_post_json", lambda *args, **kwargs: {
        "choices": [{"message": {"content": json.dumps({"complete": True, "claims": [
            {"claim": "Deployment decisions require latency and cost evidence.", "source_id": "D1", "quote": model_quote},
        ]})}}]
    })

    result = _answer_from_documents("Which deployment latency evidence is described?", [{
        "name": "paper.pdf", "page_start": 7, "text": original, "distance": 0.2,
    }])

    assert result["evidence_status"] == "supported"
    assert f'"{original}" [D1]' in result["answer"]
    assert "latency" not in result["answer"]


def test_document_answer_repairs_only_unique_model_source_id_mismatch(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    quote = "Among fraud studies, none report latency evidence."
    monkeypatch.setattr(research, "_post_json", lambda *args, **kwargs: {
        "choices": [{"message": {"content": json.dumps({"complete": True, "claims": [
            {"claim": "Fraud studies report no latency evidence.", "source_id": "D1", "quote": quote},
        ]})}}]
    })

    result = _answer_from_documents("What deployment evidence is reported for fraud studies?", [
        {"name": "overview.pdf", "page_start": 2, "text": "General deployment evidence discusses fraud studies."},
        {"name": "study.pdf", "page_start": 8, "text": quote},
    ])

    assert result["evidence_status"] == "supported"
    assert result["sources"][0]["id"] == "D2"
    assert result["sources"][0]["page_start"] == 8
    assert f'"{quote}" [D2]' in result["answer"]


def test_document_only_research_api_returns_status_and_persists_page_citation(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.db"))
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    initialize_storage()
    quote = "Fraud detection sources report no clean per-decision latency evidence."
    monkeypatch.setattr(documents, "retrieve_document_chunks", lambda *args, **kwargs: [{"name": "paper.pdf", "page_start": 5, "page_end": 5, "distance": 0.3, "text": quote}])
    monkeypatch.setattr(research, "_search", lambda *args, **kwargs: pytest.fail("document-only mode must not call Tavily"))
    monkeypatch.setattr(research, "_post_json", lambda *args, **kwargs: {
        "choices": [{"message": {"content": json.dumps({"complete": True, "claims": [{"claim": "No clean per-decision latency evidence is reported.", "source_id": "D1", "quote": quote}]})}}]
    })

    with TestClient(app) as client:
        response = client.post("/api/research", json={"topic": "What is missing for fraud detection?", "document_only": True})
        result = response.json()
        detail = client.get(f"/api/research/{result['id']}").json()

    assert response.status_code == 200
    assert result["evidence_status"] == "supported"
    assert result["sources"][0]["page_start"] == 5
    assert "[D1]" in result["report"]
    assert detail["evidence_status"] == "supported"


def test_research_report_export_preserves_citation_source_url(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.db"))
    monkeypatch.setattr(research, "_search", lambda topic: [{
        "title": "Verified paper", "url": "https://arxiv.org/abs/2401.12345", "excerpt": "Paper evidence.",
    }])
    monkeypatch.setattr(research, "_synthesize", lambda *args: "Verified finding [S1].")
    monkeypatch.setattr("backend.services.documents.retrieve_document_chunks", lambda *args, **kwargs: [])

    with TestClient(app) as client:
        created = client.post("/api/research", json={"topic": "payment fraud study"})
        assert created.status_code == 200
        exported = client.get(f"/api/research/{created.json()['id']}/export")

    assert exported.status_code == 200
    assert "[S1] Verified paper" in exported.text
    assert "https://arxiv.org/abs/2401.12345" in exported.text


def test_gap_analysis_ollama_compatible_endpoint_matrix_and_csv(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.db"))
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("OPENAI_MODEL", "llama3.2:1b")
    initialize_storage()
    monkeypatch.setattr("backend.services.gap_analysis._search", lambda *args, **kwargs: [
        {"title": "Example paper", "url": "https://example.org/paper", "published_date": "2024-04-01", "excerpt": "A limitation is that the medical question answering study used data from one hospital only. We evaluate retrieval on medical question answering."},
        {"title": "Second paper", "url": "https://example.org/second", "published_date": None, "excerpt": "We evaluate retrieval on legal case answering. Authors report a dataset limitation."},
    ])
    monkeypatch.setattr(documents, "retrieve_document_chunks", lambda *args, **kwargs: [])
    def fake_extract(record):
        fields = {field: [] for field in (
            "research_problem", "dataset", "methodology", "algorithms",
            "explainability_techniques", "main_findings", "limitations", "future_directions",
        )}
        field = "methodology"
        quote = "We evaluate retrieval on medical question answering." if record["source_id"] == "S1" else "We evaluate retrieval on legal case answering."
        fields[field] = [quote]
        return {"source_id": record["source_id"], "fields": fields, "attempts": 1}

    monkeypatch.setattr("backend.services.gap_analysis._extract_paper_json", fake_extract)
    with TestClient(app) as client:
        response = client.post("/api/gap-analysis", json={"topic": "A sufficiently detailed topic"})
        assert response.status_code == 200
        analysis = response.json()
        assert analysis["gaps"][0]["supporting_source_ids"] == ["S1"]
        assert analysis["gaps"][0]["status"] == "partially_supported"
        assert len(analysis["gaps"][0]["evidence"]) == 2
        assert analysis["gaps"][0]["supporting_source_count"] == 1
        assert analysis["gaps"][0]["contradicting_source_count"] == 1
        assert any(item["evidence_type"] == "existing_contribution" for item in analysis["gaps"][0]["evidence"])
        assert analysis["papers"][0]["title"] == "Example paper"
        assert analysis["papers"][0]["authors"] == []
        assert analysis["papers"][0]["methodology"] == "We evaluate retrieval on medical question answering."
        assert analysis["papers"][0]["url"] == "https://example.org/paper"
        assert analysis["papers"][0]["field_evidence"]["title"] == ["Example paper"]
        analysis_id = analysis["id"]
        matrix = client.get(f"/api/gap-analysis/{analysis_id}/matrix").json()
        assert matrix["papers"][0]["title"] == "Example paper"
        assert matrix["papers"][0]["identified_gaps"][0]["description"] == analysis["gaps"][0]["description"]
        assert client.get(f"/api/gap-analysis/{analysis_id}/evidence?gap_index=0").json()["sources"][0]["source_id"] == "S1"
        assert client.get("/api/gap-analysis").json()["items"][0]["id"] == analysis_id
        comparison = client.post(f"/api/gap-analysis/{analysis_id}/compare", json=["S1", "S2"])
        assert comparison.status_code == 200
        assert "methodology" in [item["field"] for item in comparison.json()["differences"]]
        assert "objective" in [item["field"] for item in comparison.json()["insufficient_data"]]
        export = client.get(f"/api/gap-analysis/{analysis_id}/export?format=csv")
        assert export.status_code == 200 and "Example paper" in export.text
        assert "publication_date" in export.text.splitlines()[0] and "abstract" in export.text.splitlines()[0] and "source_id" in export.text.splitlines()[0]
        assert "field_evidence" in export.text.splitlines()[0] and "Not reported" in export.text
        report = client.get(f"/api/gap-analysis/{analysis_id}/export?format=report")
        assert report.status_code == 200
        assert "Research Gap Validation" in report.text
        assert "Explicit limitations" in report.text
        assert "https://example.org/paper" in report.text
    assert get_gap_analysis(analysis_id)["topic"] == "A sufficiently detailed topic"


def test_local_gap_model_uses_json_parser_without_constrained_format(monkeypatch):
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("OPENAI_MODEL", "llama3.2:1b")
    observed = {}

    def fake_post(url, payload, headers, **kwargs):
        observed["payload"] = payload
        return {"choices": [{"message": {"content": '{"papers":[],"gaps":[],"summary":"ok"}'}}]}

    monkeypatch.setattr("backend.services.gap_analysis._post_json", fake_post)
    result = _model_json("payment fraud", [])

    assert result["summary"] == "ok"
    assert "response_format" not in observed["payload"]


def test_per_paper_ollama_extraction_repairs_invalid_json_once(monkeypatch):
    import backend.services.gap_analysis as gap_analysis

    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("OPENAI_MODEL", "llama3.2:1b")
    quote = "We compared Random Forest and XGBoost classifiers on the PaySim dataset."
    fields = {field: [] for field in gap_analysis.STRUCTURED_FIELDS}
    fields["methodology"] = [quote]
    payload = {"fields": fields}
    calls = []

    def fake_post(url, request, headers, **kwargs):
        calls.append(request)
        content = "not json" if len(calls) == 1 else json.dumps(payload)
        return {"message": {"content": content}}

    monkeypatch.setattr(gap_analysis, "_post_json", fake_post)
    extraction = gap_analysis._extract_paper_json({
        "source_id": "S1", "title": "Fraud classifiers", "url": "https://example.org/paper",
        "abstract": quote, "text": quote,
    })

    assert extraction["attempts"] == 2
    assert extraction["source_id"] == "S1"
    assert extraction["fields"]["methodology"] == [quote]
    assert "corrected json" in calls[1]["messages"][0]["content"].lower()
    assert all("response_format" not in call for call in calls)
    assert calls and all(call["format"]["type"] == "object" for call in calls)


def test_per_paper_ollama_schema_discards_evidence_from_another_record():
    import backend.services.gap_analysis as gap_analysis

    quote = "We evaluated XGBoost for fraud detection."
    fields = {field: [] for field in gap_analysis.STRUCTURED_FIELDS}
    fields["methodology"] = [quote]
    validated = gap_analysis._validate_paper_extraction({"fields": fields}, "S1", "Different source text.")
    assert validated["source_id"] == "S1"
    assert validated["fields"]["methodology"] == []
    assert validated["sanitized_fields"] == ["methodology"]


def test_repaired_schema_marks_misclassified_field_not_reported():
    import backend.services.gap_analysis as gap_analysis

    fields = {field: [] for field in gap_analysis.STRUCTURED_FIELDS}
    fields["dataset"] = ["XGBoost with SHAP detected fraudulent transactions effectively."]
    validated = gap_analysis._validate_paper_extraction(
        {"fields": fields},
        "S1",
        "XGBoost with SHAP detected fraudulent transactions effectively.",
    )
    assert validated["fields"]["dataset"] == []
    assert validated["sanitized_fields"] == ["dataset"]


def test_matrix_extraction_requires_explicit_limitation_or_future_direction_language():
    import backend.services.gap_analysis as gap_analysis

    fields = {field: [] for field in gap_analysis.STRUCTURED_FIELDS}
    fields["limitations"] = ["The lack of transparency makes it difficult for organizations to comply with regulatory requirements."]
    fields["future_directions"] = ["Future research is important for this field."]
    text = " ".join(fields["limitations"] + fields["future_directions"])
    rejected = gap_analysis._validate_paper_extraction({"fields": fields}, "S1", text)
    assert rejected["fields"]["limitations"] == []
    assert rejected["fields"]["future_directions"] == []

    fields["limitations"] = ["A limitation is that the study used only one dataset."]
    fields["future_directions"] = ["Future research should evaluate cross-country generalization."]
    text = " ".join(fields["limitations"] + fields["future_directions"])
    accepted = gap_analysis._validate_paper_extraction({"fields": fields}, "S1", text)
    assert accepted["fields"]["limitations"] == fields["limitations"]
    assert accepted["fields"]["future_directions"] == fields["future_directions"]


def test_matrix_gap_validation_compares_explicit_direct_evidence_and_separates_adjacent():
    limitation_one = "Centralized architectures expose sensitive transaction records and increase deployment latency."
    future_two = "Future work should evaluate federated deployment and reduce inference latency for transactions."
    addressed = "Our results evaluate federated deployment and report lower inference latency."
    adjacent = "Future research should study federated deployment and inference latency in banking."
    papers = [
        {"source_id": "S1", "title": "Direct study one", "url": "https://example.org/1", "relevance_class": "direct", "limitations": [limitation_one], "future_directions": [], "key_findings": [], "field_evidence": {"limitations": [limitation_one]}},
        {"source_id": "S2", "title": "Direct study two", "url": "https://example.org/2", "relevance_class": "direct", "limitations": [], "future_directions": [future_two], "key_findings": [], "field_evidence": {"future_directions": [future_two]}},
        {"source_id": "S3", "title": "Direct study three", "url": "https://example.org/3", "relevance_class": "direct", "limitations": [], "future_directions": [], "key_findings": [addressed], "field_evidence": {"key_findings": [addressed]}},
        {"source_id": "S4", "title": "Adjacent study", "url": "https://example.org/4", "relevance_class": "adjacent", "limitations": [], "future_directions": [adjacent], "key_findings": [], "field_evidence": {"future_directions": [adjacent]}},
    ]

    result = _compare_matrix_gap_signals(papers)
    cross_paper = next(gap for gap in result["gaps"] if gap["candidate_type"] == "inferred_cross_paper_gap")

    assert cross_paper["status"] == "partially_supported"
    assert cross_paper["supporting_source_count"] == 2
    assert cross_paper["contradicting_source_count"] == 1
    assert {item["source_id"] for item in cross_paper["evidence"] if item["polarity"] == "supports"} == {"S1", "S2"}
    assert cross_paper["evidence"][-1]["source_id"] == "S3"
    assert cross_paper["evidence"][-1]["quote"] == addressed
    assert [item["source_id"] for item in cross_paper["adjacent_evidence"]] == ["S4"]
    assert "S4" not in cross_paper["supporting_source_ids"]
    assert result["explicit_limitations"][0]["quote"] == limitation_one
    assert result["future_directions"][-1]["quote"] == adjacent


def test_matrix_gap_single_paper_signal_is_partial_not_a_cross_paper_gap_and_contribution_is_ignored():
    limitation = "The evaluation used one deployment site and did not test cross-region transfer."
    paper = {"source_id": "S1", "title": "Single direct paper", "url": "https://example.org/1", "relevance_class": "direct", "limitations": [limitation], "future_directions": [], "algorithms": ["XGBoost", "SHAP", "DeepLIFT"], "field_evidence": {"limitations": [limitation], "algorithms": ["XGBoost", "SHAP", "DeepLIFT"]}}
    result = _compare_matrix_gap_signals([paper])

    assert len(result["gaps"]) == 1
    assert result["gaps"][0]["candidate_type"] == "explicit_limitation"
    assert result["gaps"][0]["status"] == "partially_supported"
    assert "does not establish" in result["gaps"][0]["significance"]
    assert "XGBoost" not in result["gaps"][0]["description"]


def test_matrix_gap_ignores_unverified_or_missing_field_text():
    paper = {"source_id": "S1", "title": "Direct paper", "url": "https://example.org/1", "relevance_class": "direct", "limitations": ["No evidence provided for this claim."], "future_directions": [], "field_evidence": {"limitations": []}}
    result = _compare_matrix_gap_signals([paper])
    assert result["gaps"] == []
    assert result["explicit_limitations"] == []


def test_gap_signal_from_other_fraud_domain_is_excluded_from_payment_topic_support():
    quote = "Future research should explore deep learning for enhanced financial statement fraud detection."
    paper = {"source_id": "S1", "title": "Mobile money fraud study", "url": "https://example.org/1", "relevance_class": "direct", "limitations": [], "future_directions": [quote], "field_evidence": {"future_directions": [quote]}}
    result = _compare_matrix_gap_signals([paper], "Explainable AI for digital payment fraud detection")

    assert result["future_directions"][0]["quote"] == quote
    assert result["excluded_scope_signals"][0]["source_id"] == "S1"
    assert result["gaps"] == []


def test_existing_same_paper_contribution_is_returned_as_contrary_evidence():
    direction = "Future research should evaluate combined models and interpretable explanations for fraud detection."
    contribution = "We combine Random Forest and XGBoost in an ensemble model."
    paper = {
        "source_id": "S1", "title": "Explainable AI ensemble fraud detection", "url": "https://example.org/1",
        "relevance_class": "direct", "limitations": [], "future_directions": [direction],
        "algorithms": [contribution], "field_evidence": {"future_directions": [direction], "algorithms": [contribution]},
    }
    result = _compare_matrix_gap_signals([paper], "Explainable AI for payment fraud detection")
    gap = result["gaps"][0]

    assert gap["candidate_type"] == "explicit_future_direction"
    assert gap["status"] == "partially_supported"
    assert gap["supporting_source_count"] == 1
    assert gap["contradicting_source_count"] == 1
    assert any(item["evidence_type"] == "existing_contribution" and item["quote"] == contribution for item in gap["evidence"])


def test_project_environment_prefers_root_env_and_falls_back_safely(monkeypatch, tmp_path):
    project = tmp_path / "project"
    (project / "backend").mkdir(parents=True)
    (project / ".env").write_text("TAVILY_API_KEY=root-test-value\n", encoding="utf-8")
    (project / "backend" / ".env").write_text("TAVILY_API_KEY=backend-test-value\n", encoding="utf-8")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    selected = load_project_environment(project)

    assert selected == project / ".env"
    assert os.getenv("TAVILY_API_KEY") == "root-test-value"
    assert (project / ".env").is_file()

    monkeypatch.setenv("TAVILY_API_KEY", "already-set-value")
    assert load_project_environment(project) == project / ".env"
    assert os.getenv("TAVILY_API_KEY") == "already-set-value"

    # A directory named .env cannot be read by python-dotenv; use backend/.env.
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    fallback_project = tmp_path / "fallback"
    (fallback_project / ".env").mkdir(parents=True)
    (fallback_project / "backend").mkdir()
    (fallback_project / "backend" / ".env").write_text("TAVILY_API_KEY=fallback-test-value\n", encoding="utf-8")
    assert load_project_environment(fallback_project) == fallback_project / "backend" / ".env"
    assert os.getenv("TAVILY_API_KEY") == "fallback-test-value"


def test_tavily_search_sends_loaded_key_without_exposing_it(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key-do-not-print")
    monkeypatch.setattr(research, "_fetch_article_metadata", lambda url: {})
    observed = {}

    def fake_post(url, payload, headers, **kwargs):
        observed["url"] = url
        observed["key"] = payload["api_key"]
        observed["query"] = payload["query"]
        observed["domains"] = payload["include_domains"]
        observed.update(kwargs)
        return {"results": [
            {"title": "AI Digital Payment Fraud Detection Study | Springer Nature Link", "url": "https://link.springer.com/article/10.1/payment-fraud", "score": 0.95, "raw_content": "Authors\nJane Doe, John Smith\nPublished online: 2024\nAbstract\nThis study investigates AI digital payment fraud detection using a machine learning method. The authors evaluate real-world transactions and report their experimental findings in detail."},
            {"title": "AI Digital Payment Fraud Detection Study | Springer Nature Link", "url": "https://arxiv.org/abs/2401.12345", "score": 0.9, "content": "Duplicate record with relevant payment fraud detection research details, methods, and study outcomes."},
            {"title": "Payment Fraud Detection - PayPal Business Resource Center", "url": "https://www.paypal.com/us/brc/article/payment-fraud-detection-machine-learning", "score": 0.99, "content": "Marketing page with general payment fraud products and business advice."},
            {"title": "Search results", "url": "https://link.springer.com/search?query=payment+fraud", "score": 0.99, "content": "Navigation page for the publisher website."},
            {"title": "AI Digital Payment Fraud Detection Study", "url": "https://link.springer.com/article/10.1/navigation", "score": 0.99, "content": "Accept cookies. Menu. Browse journals. Sign in. Related articles and publisher tools."},
            {"title": "Retracted: Payment fraud detection study", "url": "https://ieeexplore.ieee.org/document/1234567", "score": 0.99, "content": "This retracted study describes payment fraud detection methodology, data, and experimental results."},
        ]}

    monkeypatch.setattr(research, "_post_json", fake_post)
    results = research._search("AI digital payment fraud detection")
    assert len(results) == 1
    assert results[0]["url"] == "https://link.springer.com/article/10.1/payment-fraud"
    assert results[0]["title"] == "AI Digital Payment Fraud Detection Study"
    assert results[0]["authors"] == ["Jane Doe", "John Smith"]
    assert results[0]["year"] == 2024
    assert results[0]["abstract"].startswith("This study investigates")
    assert results[0]["quality_score"] >= 0.5
    assert results[0]["relevance_score"] > 0
    assert observed["key"] == "test-key-do-not-print"
    assert "Google Scholar indexed" in observed["query"]
    assert "ieeexplore.ieee.org" in observed["domains"]
    assert observed["provider"] == "Tavily search"
    assert observed["read_timeout"] == 120
    assert len(results.audit["queries"]) == 3
    assert results.audit["total_results_retrieved"] == 18
    assert results.audit["directly_relevant_count"] == 1
    assert results[0]["relevance_class"] == "direct"
    assert results[0]["retention_reason"]


def test_tavily_keeps_adjacent_papers_separate_and_audits_rejections(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key-do-not-print")
    monkeypatch.setattr(research, "_fetch_article_metadata", lambda url: {})
    def fake_post(*args, **kwargs):
        return {"results": [
            {"title": "Credit Card Fraud Detection with Machine Learning", "url": "https://link.springer.com/article/10.1/card-fraud", "score": 0.91, "raw_content": "Abstract\nThis study compares machine learning models for credit card fraud detection using a transaction dataset. Results report performance across several classifiers."},
            {"title": "Explainable AI for Clinical Diagnosis", "url": "https://link.springer.com/article/10.1/clinical-xai", "score": 0.90, "raw_content": "Abstract\nThis study evaluates explainable AI for clinical diagnosis using hospital data and reports model findings."},
        ]}
    monkeypatch.setattr(research, "_post_json", fake_post)

    results = research._search("Explainable AI and machine learning for digital payment fraud detection")

    assert len(results) == 1
    assert results[0]["relevance_class"] == "adjacent"
    assert "explainability" in results[0]["retention_reason"]
    assert results.audit["adjacent_count"] == 1
    assert results.audit["rejected_count"] == 5
    assert all(item["reason"] for item in results.audit["rejected_results"])


def test_paper_metadata_uses_full_page_title_and_marks_missing_values():
    metadata = research._paper_metadata(
        {"title": "Explainable AI for payment fraud...", "url": "https://arxiv.org/abs/2405.11111"},
        "Title: Explainable AI for Digital Payment Fraud Detection Using Interpretable Machine Learning\nAbstract\nThis paper studies payment fraud detection with interpretable machine learning methods and reports results.",
        0.8,
    )

    assert metadata["title"] == "Explainable AI for Digital Payment Fraud Detection Using Interpretable Machine Learning"
    assert metadata["authors"] == []
    assert metadata["year"] is None
    assert metadata["abstract"].startswith("This paper studies")
    truncated = research._paper_metadata(
        {"title": "An Explainable Ensemble Model for Credit Card Fraud Detection Using ...", "url": "https://ieeexplore.ieee.org/document/11160164"},
        "Abstract\nThis paper evaluates explainable machine learning for credit card fraud detection with transaction data and reports experiments.",
        0.8,
    )
    assert truncated["title"] == "Title unavailable from retrieved page"
    section_label = research._paper_metadata(
        {"title": "Interpretable fraud detection"},
        "Authors\nContributions\n## Abstract\nThis paper evaluates explainable machine learning for credit card fraud detection and reports comparative experiments.",
        0.8,
    )
    assert section_label["authors"] == []
    assert research._paper_metadata(
        {"title": "Explainable fraud detection", "abstract": "## 1. Introduction This text begins the article body, not its abstract."},
        "",
        0.7,
    )["abstract"] is None


def test_scholarly_html_rendering_and_article_pdf_urls_are_accepted():
    assert research._is_academic_article_url("https://ar5iv.labs.arxiv.org/html/2105.06314")
    assert research._is_academic_article_url("https://arxiv.org/html/2505.10050v1")
    assert research._is_academic_article_url("https://ieeexplore.ieee.org/iel8/11400705/11400706/11401386.pdf")
    assert research._is_academic_article_url("https://www.mdpi.com/2076-3417/15/22/12073")
    assert research._is_academic_article_url("https://www.mdpi.com/2073-431x/14/4/120")
    assert not research._is_academic_article_url("https://ieeexplore.ieee.org/iel8/not-a-paper.pdf")
    relevance, _, concepts = research._classify_academic_relevance(
        "Explainable AI for digital payment fraud detection",
        "Fraud Detection Models and their Explanations for a Buy-Now-Pay-Later Application",
        None,
        "",
    )
    assert relevance == "direct"
    assert "payment/transaction domain" in concepts


def test_tavily_rejects_academic_but_off_topic_pages(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "test-key-do-not-print")
    monkeypatch.setattr(research, "_fetch_article_metadata", lambda url: {})
    def fake_post(*args, **kwargs):
        return {"results": [
            {"title": "Recent Advances in AI for Health Informatics", "url": "https://pmc.ncbi.nlm.nih.gov/articles/PMC1234567/", "score": 0.99, "raw_content": "Abstract\nThis research studies machine learning for health records and clinical workflows. The dataset includes patient records and evaluation findings."},
            {"title": "Digital Payment Adoption: A Systematic Review", "url": "https://www.frontiersin.org/journals/sustainability/articles/10.3389/frsus.2023.123456/full", "score": 0.97, "raw_content": "Abstract\nThis paper studies digital payment adoption and user trust. It reviews barriers and stakeholder influence. Search references include fraud detection and explainable machine learning."},
            {"title": "Explainable Machine Learning for Digital Payment Fraud Detection", "url": "https://arxiv.org/abs/2405.11111", "score": 0.84, "raw_content": "Abstract\nThis study investigates explainable machine learning for digital payment fraud detection. We evaluate a fraud dataset and describe methods and findings."},
        ]}
    monkeypatch.setattr(research, "_post_json", fake_post)

    results = research._search("Explainable AI and machine learning for digital payment fraud detection research papers 2023-2026")

    assert [result["title"] for result in results] == ["Explainable Machine Learning for Digital Payment Fraud Detection"]


def test_paper_year_is_not_inferred_from_reference_body_text():
    metadata = research._paper_metadata({"title": "Publisher paper", "url": "https://arxiv.org/abs/2405.11111", "published_date": None}, "Abstract\nThis paper studies fraud detection.\nReferences\nSmith (2023) studied payment adoption.", 0.8)

    assert metadata["year"] is None


def test_report_citations_resolve_and_unsupported_statistics_are_flagged():
    records = [{"id": "S1", "title": "Verified paper", "url": "https://arxiv.org/abs/2401.12345", "excerpt": "The dataset contains 1,000 transactions. The model achieved 92% accuracy."}]
    report = "The dataset contains 1,000 transactions [S1].\nThe model achieved 99% accuracy [S1].\nA separate finding is 88% [S9]."

    validated = _validate_report_evidence(report, records)

    assert "1,000 transactions [S1]" in validated
    assert "Unverified" in validated
    assert "99% accuracy [S1]" in validated
    assert "[S9]" not in validated


def test_report_includes_clickable_retrieved_source_index_when_model_omits_citations():
    source = {"id": "S1", "title": "Actual publisher paper", "url": "https://arxiv.org/abs/2401.12345", "excerpt": "Paper evidence."}

    validated = _validate_report_evidence("A claim with no model citation.", [source])

    assert "The model did not return verifiable citations" in validated
    assert "## Retrieved evidence" in validated
    assert '"Paper evidence." [S1]' in validated
    assert "A claim with no model citation." not in validated
    assert "## Retrieved sources" in validated
    assert "[S1] Actual publisher paper" in validated


def test_provider_read_timeout_is_not_retried(monkeypatch):
    calls = []

    def timed_out(*args, **kwargs):
        calls.append(1)
        raise httpx.ReadTimeout("read timed out")

    monkeypatch.setattr(research.httpx, "post", timed_out)
    with pytest.raises(RuntimeError, match="request was not retried"):
        research._post_json("http://provider.invalid", {}, {}, provider="Test provider", retries=1)
    assert len(calls) == 1


def test_gap_analysis_builds_cautious_candidate_from_quoted_limitation(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.db"))
    initialize_storage()
    excerpt = "The study evaluates one hospital only. A limitation is that the sample includes one clinical site. Future research should validate the method across multiple hospitals."
    monkeypatch.setattr("backend.services.gap_analysis._search", lambda *args, **kwargs: [{
        "title": "Clinical evaluation paper", "url": "https://example.org/clinical", "published_date": "2024-05-01", "excerpt": excerpt,
    }])
    monkeypatch.setattr(documents, "retrieve_document_chunks", lambda *args, **kwargs: [])
    monkeypatch.setattr("backend.services.gap_analysis._extract_paper_json", lambda record: (_ for _ in ()).throw(RuntimeError("invalid JSON")))

    result = run_gap_analysis("clinical evaluation limits")

    assert result["gaps"]
    gap = result["gaps"][0]
    assert gap["status"] == "partially_supported"
    assert gap["supporting_source_ids"] == ["S1"]
    assert gap["evidence"][0]["quote"] == "A limitation is that the sample includes one clinical site."
    assert result["sources"][0]["url"] == "https://example.org/clinical"


def test_gap_analysis_keeps_publisher_references_when_model_extracts_no_papers(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.db"))
    initialize_storage()
    monkeypatch.setattr("backend.services.gap_analysis._search", lambda *args, **kwargs: [
        {"title": "Study A", "url": "https://link.springer.com/article/10.1/example", "published_date": "2025-01-01", "excerpt": "A research study reports its method and sample."},
        {"title": "Study B", "url": "https://ieeexplore.ieee.org/document/1234567", "published_date": None, "excerpt": "An empirical study reports its findings."},
    ])
    monkeypatch.setattr(documents, "retrieve_document_chunks", lambda *args, **kwargs: [])
    monkeypatch.setattr("backend.services.gap_analysis._extract_paper_json", lambda record: (_ for _ in ()).throw(RuntimeError("invalid JSON")))

    result = run_gap_analysis("payment fraud detection")

    assert len(result["papers"]) == 2
    assert [paper["extraction_status"] for paper in result["papers"]] == ["source_metadata", "reference_only"]
    assert all(paper["objective"] is None and paper["limitations"] == [] for paper in result["papers"])
    assert [paper["url"] for paper in result["papers"]] == [record["url"] for record in result["sources"]]


def test_paper_identity_metadata_cannot_be_overwritten_by_model_guesses():
    record = {
        "source_id": "S1", "title": "Publisher title", "url": "https://arxiv.org/abs/2401.12345",
        "authors": ["Publisher Author"], "year": 2023, "abstract": "Publisher abstract.",
        "kind": "web", "publication_date": "2023-02-01", "text": "Fake Author is mentioned in another work published in 2025.",
    }
    paper = {
        "authors": ["Fake Author"], "year": 2025,
        "field_quotes": {"authors": ["Fake Author"], "year": ["2025"]},
    }

    cleaned = _clean_paper(paper, record)

    assert cleaned["authors"] == ["Publisher Author"]
    assert cleaned["year"] == 2023


def test_matrix_fields_keep_exact_source_basis_and_relevance_class():
    abstract = "We evaluate XGBoost with SHAP on the PaySim dataset. The method detects mobile money fraud."
    page_text = abstract + " A limitation is that only synthetic transactions were evaluated."
    record = {
        "source_id": "S1", "source_reference": "S1", "title": "Payment fraud paper",
        "url": "https://arxiv.org/abs/2401.12345", "authors": ["A. Author"], "year": 2024,
        "abstract": abstract, "kind": "web", "publication_date": "2024-01-01",
        "relevance_class": "adjacent", "retention_reason": "Adjacent scope",
        "text": page_text,
    }
    paper = {
        "field_quotes": {
            "objective": ["The method detects mobile money fraud."],
            "dataset_or_sample": ["We evaluate XGBoost with SHAP on the PaySim dataset."],
            "algorithms": ["XGBoost"], "explainability_techniques": ["SHAP"],
            "limitations": ["A limitation is that only synthetic transactions were evaluated."],
        },
        "algorithms": ["XGBoost"], "explainability_techniques": ["SHAP"],
    }

    cleaned = _clean_paper(paper, record)

    assert cleaned["title"] == "Payment fraud paper"
    assert cleaned["relevance_class"] == "adjacent"
    assert cleaned["source_reference"] == "S1"
    assert cleaned["algorithms"] == ["XGBoost"]
    assert cleaned["explainability_techniques"] == ["SHAP"]
    assert cleaned["field_evidence_basis"]["objective"] == "Abstract"
    assert cleaned["field_evidence_basis"]["limitations"] == "Retrieved page text (not full-text verified)"
    assert "full paper text was not verified" in cleaned["evidence_scope"]


def test_matrix_splits_only_explicit_author_year_title_suffix():
    title, authors, year = _title_metadata(
        "Explainable AI for mobile money fraud detection - Deepshika Vijayanand, Girijakumari Sreekantan Smrithy, 2025"
    )
    assert title == "Explainable AI for mobile money fraud detection"
    assert authors == ["Deepshika Vijayanand", "Girijakumari Sreekantan Smrithy"]
    assert year == 2025
    assert _title_metadata("Fraud Detection in Digital Payments")[1:] == ([], None)


def test_matrix_can_source_algorithm_names_from_the_paper_title():
    record = {
        "source_id": "S1", "title": "Explainable Fraud Detection using SHAP and LIME",
        "url": "https://arxiv.org/abs/2401.12345", "authors": [], "year": None,
        "abstract": None, "kind": "web", "publication_date": None,
        "text": "Retrieved page excerpt without technique details.",
    }
    paper = _clean_paper({"field_quotes": {"explainability_techniques": ["unsupported SHAP statement"]}}, record)
    assert paper["explainability_techniques"] == ["SHAP", "LIME"]
    assert paper["field_evidence_basis"]["explainability_techniques"] == "Title metadata"


def test_matrix_keeps_all_retrieved_papers_when_ollama_returns_invalid_json(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.db"))
    initialize_storage()
    records = []
    for index in range(5):
        records.append({
            "title": f"Fraud detection study {index}",
            "url": f"https://arxiv.org/abs/2401.1234{index}",
            "authors": [f"Author {index}"], "year": 2024, "published_date": "2024-01-01",
            "abstract": "This study presents an explainable fraud detection approach. We combine XGBoost with SHAP and evaluate the model on the PaySim dataset. Results show improved detection of fraudulent transactions.",
            "excerpt": "This study presents an explainable fraud detection approach. We combine XGBoost with SHAP and evaluate the model on the PaySim dataset. Results show improved detection of fraudulent transactions.",
            "relevance_class": "adjacent" if index == 4 else "direct",
            "retention_reason": "Source-level topic match.",
        })
    monkeypatch.setattr("backend.services.gap_analysis._search", lambda *args, **kwargs: records)
    monkeypatch.setattr(documents, "retrieve_document_chunks", lambda *args, **kwargs: [])
    monkeypatch.setattr("backend.services.gap_analysis._extract_paper_json", lambda record: (_ for _ in ()).throw(RuntimeError("invalid JSON")))

    result = run_gap_analysis("explainable payment fraud detection")

    assert len(result["papers"]) == 5
    assert [paper["relevance_class"] for paper in result["papers"]].count("direct") == 4
    assert [paper["relevance_class"] for paper in result["papers"]].count("adjacent") == 1
    first = result["papers"][0]
    assert first["research_problem"] == "This study presents an explainable fraud detection approach."
    assert first["algorithms"] == ["XGBoost"]
    assert first["explainability_techniques"] == ["SHAP"]
    assert first["dataset_or_sample"] == "PaySim"
    assert first["field_evidence_basis"]["research_problem"] == "Abstract"
    assert first["limitations"] == []
    assert first["url"] == records[0]["url"]
    assert "Not reported" in first["evidence_scope"] or "not verified" in first["evidence_scope"]


def test_research_excerpt_prioritizes_exact_method_and_limitation_sentences():
    text = "General introduction without study detail. The method uses a retrospective cohort. A limitation is that only one hospital was included. Closing boilerplate."
    excerpt = _select_research_excerpt(text, "hospital cohort evaluation", 115)

    assert "The method uses a retrospective cohort." in excerpt
    assert "A limitation is that only one hospital was included." in excerpt
    assert "General introduction" not in excerpt


def test_supported_gap_requires_two_distinct_quote_checked_papers(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.db"))
    initialize_storage()
    sources = [
        {"title": "Paper A", "url": "https://example.org/a", "excerpt": "A limitation is that clinical answer retrieval has only been evaluated in one care setting."},
        {"title": "Paper B", "url": "https://example.org/b", "excerpt": "A limitation is that clinical answer retrieval has only been evaluated in one care setting."},
    ]
    monkeypatch.setattr("backend.services.gap_analysis._search", lambda *args, **kwargs: sources)
    monkeypatch.setattr(documents, "retrieve_document_chunks", lambda *args, **kwargs: [])
    monkeypatch.setattr("backend.services.gap_analysis._extract_paper_json", lambda record: (_ for _ in ()).throw(RuntimeError("invalid JSON")))

    result = run_gap_analysis("clinical answer retrieval")

    assert result["gaps"][0]["status"] == "supported"
    assert result["gaps"][0]["supporting_source_ids"] == ["S1", "S2"]


def test_study_contributions_are_not_promoted_to_research_gaps(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.db"))
    initialize_storage()
    excerpt = "We evaluated nine machine learning models and used SHAP, LIME and DeepLIFT to explain predictions."
    monkeypatch.setattr("backend.services.gap_analysis._search", lambda *args, **kwargs: [{
        "title": "Fraud explainability study", "url": "https://arxiv.org/abs/2401.12345", "excerpt": excerpt,
    }])
    monkeypatch.setattr(documents, "retrieve_document_chunks", lambda *args, **kwargs: [])
    monkeypatch.setattr("backend.services.gap_analysis._extract_paper_json", lambda record: (_ for _ in ()).throw(RuntimeError("invalid JSON")))

    result = run_gap_analysis("fraud explainability")

    assert result["gaps"] == []
    assert result["unverified_candidates"] == []


def test_gap_retrieval_requests_ten_sources_and_preserves_metrics_and_comparison(monkeypatch, tmp_path):
    monkeypatch.setenv("RESEARCH_DB_PATH", str(tmp_path / "research.db"))
    initialize_storage()
    captured = {}
    sources = [
        {"title": f"Paper {i}", "url": f"https://arxiv.org/abs/240{i}.12345", "excerpt": f"The F1-score was {0.7 + i / 100:.2f}."}
        for i in range(1, 3)
    ]
    def search(*args, **kwargs):
        captured.update(kwargs)
        return sources
    monkeypatch.setattr("backend.services.gap_analysis._search", search)
    monkeypatch.setattr(documents, "retrieve_document_chunks", lambda *args, **kwargs: [])
    monkeypatch.setattr("backend.services.gap_analysis._extract_paper_json", lambda record: (_ for _ in ()).throw(RuntimeError("invalid JSON")))

    result = run_gap_analysis("fraud detection")

    assert captured["max_results"] == 10
    assert len(result["papers"]) == 2
    assert all(paper["evaluation_metrics"] for paper in result["papers"])
    assert result["comparative_evidence"] is not None
    assert "evaluation_metrics" in [field["field"] for field in result["comparative_evidence"]["differences"]]


def test_comparison_only_flags_directly_opposed_quote_verified_findings():
    papers = [
        {"source_id": "S1", "title": "Study one", "key_findings": ["The model is effective for fraud detection."]},
        {"source_id": "S2", "title": "Study two", "key_findings": ["The model is not effective for fraud detection."]},
    ]

    comparison = compare_paper_records({"papers": papers, "gaps": []}, ["S1", "S2"])

    assert len(comparison["conflicting_findings"]) == 1
    assert comparison["conflicting_findings"][0]["papers"][0]["evidence"] == papers[0]["key_findings"][0]


def test_gap_quote_must_match_claim_concept():
    from backend.services.gap_analysis import _excerpt_matches_gap

    assert _excerpt_matches_gap("Clinical retrieval across care settings needs evaluation", "Clinical answer retrieval was evaluated across a single care setting.")
    assert not _excerpt_matches_gap("Federated learning lacks privacy guarantees", "The study used a balanced dataset and reported a high accuracy score.")
