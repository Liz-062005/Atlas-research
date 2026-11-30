from pathlib import Path
import logging

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import PlainTextResponse, StreamingResponse
import csv
import io
from datetime import datetime, timezone

from backend.models.research import ResearchRequest
from backend.services.research import NoResearchSourcesError, run_research
from backend.services.storage import get_research, list_research, list_gap_analyses
from backend.services.documents import OCRProcessingError, OCRUnavailableError, ingest_pdf
from backend.services.gap_analysis import run_gap_analysis
from backend.services.storage import get_gap_analysis
from backend.services.gap_analysis import compare_paper_records
from backend.services.ollama import get_ollama_status

router = APIRouter()
logger = logging.getLogger(__name__)


@router.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok"}


@router.get("/api/config")
def app_config() -> dict[str, bool]:
    """Expose configured capabilities, never secret values."""
    import os

    ollama_status = get_ollama_status()
    has_remote_llm_key = bool(os.getenv("OPENAI_API_KEY"))
    llm_ready = has_remote_llm_key or (
        ollama_status["ollama_available"] and ollama_status["chat_model_available"]
    )
    embedding_ready = has_remote_llm_key or (
        ollama_status["ollama_available"] and ollama_status["embedding_model_available"]
    )
    return {
        "web_search": bool(os.getenv("TAVILY_API_KEY")),
        "tavily_configured": bool(os.getenv("TAVILY_API_KEY")),
        "llm": llm_ready,
        "pdf_ingestion": embedding_ready,
        **ollama_status,
    }


@router.post("/api/research")
def create_research(request: ResearchRequest):
    try:
        return run_research(request.topic.strip(), document_only=request.document_only)
    except NoResearchSourcesError as exc:
        logger.info("Research returned no usable evidence: %s", exc)
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ValueError as exc:
        logger.warning("Research configuration or input error: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        # Provider-specific RuntimeError details identify the failing stage without logging credentials.
        logger.exception("Research request failed: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/api/research")
def research_history():
    return {"items": list_research()}


@router.post("/api/gap-analysis")
def create_gap_analysis(request: ResearchRequest):
    try:
        return run_gap_analysis(request.topic.strip())
    except ValueError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.exception("Gap analysis request failed: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/api/gap-analysis")
def gap_analysis_history():
    return {"items": list_gap_analyses()}


@router.get("/api/gap-analysis/{analysis_id}")
def gap_analysis_detail(analysis_id: str):
    item = get_gap_analysis(analysis_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Gap analysis not found")
    return item


@router.get("/api/gap-analysis/{analysis_id}/matrix")
def evidence_matrix(analysis_id: str):
    item = get_gap_analysis(analysis_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Gap analysis not found")
    return {"analysis_id": analysis_id, "topic": item["topic"], "papers": item["papers"]}


@router.get("/api/gap-analysis/{analysis_id}/evidence")
def gap_evidence(analysis_id: str, gap_index: int):
    item = get_gap_analysis(analysis_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Gap analysis not found")
    if gap_index < 0 or gap_index >= len(item["gaps"]):
        raise HTTPException(status_code=404, detail="Research gap not found")
    gap = item["gaps"][gap_index]
    ids = set(gap["supporting_source_ids"] + gap["contradicting_source_ids"])
    return {
        "gap": gap,
        "sources": [source for source in item["sources"] if source["source_id"] in ids],
        "evidence": gap["evidence"],
    }


@router.post("/api/gap-analysis/{analysis_id}/compare")
def compare_papers(analysis_id: str, paper_ids: list[str]):
    item = get_gap_analysis(analysis_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Gap analysis not found")
    try:
        return compare_paper_records(item, paper_ids)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.get("/api/gap-analysis/{analysis_id}/export")
def export_matrix(analysis_id: str, format: str = "csv"):
    item = get_gap_analysis(analysis_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Gap analysis not found")
    if format.lower() in {"report", "md", "markdown"}:
        lines = [
            f"# Research Gap Validation: {item['topic']}", "",
            f"Generated: {item.get('created_at', 'Not reported')}", "",
            item.get("confidence_note", "Evidence is limited to retrieved, source-checked excerpts."), "",
            "## Assessment method", "",
            (item.get("research_gap_validation") or {}).get("note", "Only verified matrix evidence is used."), "",
            "## Potential cross-paper gaps and single-paper signals", "",
        ]
        if not item.get("gaps"):
            lines.extend(["No evidence-supported potential gaps were identified from the retrieved matrix excerpts.", ""])
        for gap in item.get("gaps", []):
            lines.extend([
                f"### {gap.get('description', 'Potential gap')}", "",
                f"**Classification:** {gap.get('status', 'unverified').replace('_', ' ').title()}  ",
                f"**Basis:** {gap.get('candidate_type', 'unverified candidate').replace('_', ' ').title()}  ",
                f"**Supporting direct sources:** {gap.get('supporting_source_count', 0)}  ",
                f"**Contradicting direct sources:** {gap.get('contradicting_source_count', 0)}", "",
                f"**Why it may be a gap:** {gap.get('significance', 'Not reported')}", "",
                f"**Assessment:** {gap.get('reason', 'Insufficient evidence')}", "",
                f"**Further investigation:** {gap.get('recommendation', 'Not reported')}", "",
                "**Evidence excerpts:**", "",
            ])
            evidence = gap.get("evidence", [])
            if not evidence:
                lines.extend(["- No direct source excerpts were verified.", ""])
            for evidence_item in evidence:
                polarity = evidence_item.get("polarity", "supports").title()
                source = f"[{evidence_item.get('source_id', 'Not reported')}] {evidence_item.get('title', 'Not reported')}"
                url = evidence_item.get("url")
                if url:
                    source = f"[{source}]({url})"
                lines.extend([f"- **{polarity} · {evidence_item.get('evidence_type', 'evidence').replace('_', ' ')}:** {source}", f"  > {evidence_item.get('quote', '')}"])
            if gap.get("adjacent_evidence"):
                lines.extend(["", "**Adjacent evidence (excluded from direct source counts):**", ""])
                for evidence_item in gap["adjacent_evidence"]:
                    url = evidence_item.get("url")
                    source = f"[{evidence_item.get('source_id')}] {evidence_item.get('title', 'Not reported')}"
                    if url:
                        source = f"[{source}]({url})"
                    lines.extend([f"- {source}", f"  > {evidence_item.get('quote', '')}"])
            lines.append("")
        validation = item.get("research_gap_validation") or {}
        for heading, key in (("Explicit limitations", "explicit_limitations"), ("Explicit future research directions", "future_directions")):
            lines.extend([f"## {heading}", ""])
            entries = validation.get(key, [])
            if not entries:
                lines.extend(["No verified excerpts reported.", ""])
            for entry in entries:
                source = f"[{entry.get('source_id', 'Not reported')}] {entry.get('title', 'Not reported')}"
                if entry.get("url"):
                    source = f"[{source}]({entry['url']})"
                lines.extend([f"- **{entry.get('relevance_class', 'direct').title()} · {source}:** {entry.get('quote', '')}"])
            lines.append("")
        excluded = validation.get("excluded_scope_signals", [])
        lines.extend(["## Explicit statements excluded from target-topic gap support", ""])
        if not excluded:
            lines.extend(["No retrieved limitation or future-direction excerpt was excluded by the topic-scope check.", ""])
        for entry in excluded:
            source = f"[{entry.get('source_id', 'Not reported')}] {entry.get('title', 'Not reported')}"
            if entry.get("url"):
                source = f"[{source}]({entry['url']})"
            lines.extend([f"- {source}", f"  > {entry.get('quote', '')}", f"  - {entry.get('topic_alignment', 'Topic scope mismatch.')}", ""])
        return PlainTextResponse(
            "\n".join(lines), media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f"attachment; filename=research-gap-report-{analysis_id}.md"},
        )
    if format.lower() != "csv":
        raise HTTPException(status_code=400, detail="Supported exports: csv, report")
    columns = ["title", "authors", "year", "research_problem", "dataset_or_sample", "algorithms", "explainability_techniques", "methodology", "abstract", "publication_date", "technologies", "evaluation_metrics", "key_findings", "limitations", "future_directions", "identified_gaps", "relevance_class", "retention_reason", "structured_extraction_status", "structured_extraction_attempts", "structured_extraction_sanitized_fields", "evidence_scope", "field_evidence_basis", "field_evidence", "source_reference", "source_id", "kind", "source_title", "url"]
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=columns)
    writer.writeheader()
    for paper in item["papers"]:
        row = {}
        for key in columns:
            value = paper.get(key)
            if isinstance(value, list):
                value = "; ".join(map(str, value))
            row[key] = value if value not in (None, "") else "Not reported"
        row["identified_gaps"] = "; ".join(gap["description"] for gap in paper.get("identified_gaps", [])) or "Not reported"
        row["field_evidence_basis"] = "; ".join(f"{field}: {basis}" for field, basis in (paper.get("field_evidence_basis") or {}).items()) or "Not reported"
        row["field_evidence"] = "; ".join(f"{field}: {' | '.join(quotes)}" for field, quotes in (paper.get("field_evidence") or {}).items()) or "Not reported"
        # Source-derived cells are untrusted; prevent spreadsheet formula execution.
        writer.writerow({key: f"'{value}" if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")) else value for key, value in row.items()})
    return StreamingResponse(iter([output.getvalue()]), media_type="text/csv", headers={"Content-Disposition": f"attachment; filename=evidence-matrix-{analysis_id}.csv"})


@router.get("/api/research/{research_id}")
def research_detail(research_id: str):
    result = get_research(research_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Research report not found")
    return result


@router.get("/api/research/{research_id}/export", response_class=PlainTextResponse)
def export_research(research_id: str):
    result = get_research(research_id)
    if result is None:
        raise HTTPException(status_code=404, detail="Research report not found")
    lines = [f"# {result['topic']}", "", result["report"], "", "## Sources"]
    lines.extend(f"[{source.get('id', i)}] {source['title']}" + (f" — {source['url']}" if source.get("url") else "") for i, source in enumerate(result["sources"], 1))
    return PlainTextResponse("\n".join(lines), headers={"Content-Disposition": f"attachment; filename=research-{research_id}.md"})


@router.post("/api/documents")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename or Path(file.filename).suffix.lower() != ".pdf":
        raise HTTPException(status_code=400, detail="Upload a PDF file")
    content = await file.read(20 * 1024 * 1024 + 1)
    if len(content) > 20 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="PDF must be 20 MB or smaller")
    try:
        return ingest_pdf(file.filename, content)
    except ValueError as exc:
        status_code = 503 if "OPENAI_API_KEY" in str(exc) else 422
        raise HTTPException(status_code=status_code, detail=str(exc)) from exc
    except OCRUnavailableError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except OCRProcessingError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        logger.exception("PDF processing request failed: %s", exc)
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@router.get("/api/documents")
def documents():
    from backend.services.storage import list_documents

    return {"items": list_documents()}
