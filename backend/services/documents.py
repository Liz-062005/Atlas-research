"""PDF text extraction, chunking, Chroma persistence, and semantic retrieval."""

import os
import re
import shutil
import uuid

import chromadb
import pymupdf
from openai import OpenAI
import httpx

from backend.services.storage import save_document

MIN_SELECTABLE_TEXT_CHARACTERS = 30


class OCRUnavailableError(RuntimeError):
    """Raised when a scanned PDF needs OCR but Tesseract is unavailable."""


class OCRProcessingError(RuntimeError):
    """Raised when Tesseract cannot process an OCR-required PDF page."""


def _collection():
    directory = os.getenv("CHROMA_PATH", "data/chroma")
    client = chromadb.PersistentClient(path=directory)
    return client.get_or_create_collection("research_documents")


def _embed(texts: list[str]) -> list[list[float]]:
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")
    local_endpoint = base_url.startswith(("http://localhost", "http://127.0.0.1"))
    key = os.getenv("OPENAI_API_KEY") or ("ollama" if local_endpoint else "")
    if not key:
        raise ValueError("PDF embeddings require OPENAI_API_KEY or a configured local OpenAI-compatible endpoint.")
    provider = "Ollama embeddings" if local_endpoint else "Embedding provider"
    client = OpenAI(
        api_key=key,
        base_url=base_url,
        timeout=httpx.Timeout(180, connect=5 if local_endpoint else 10, write=30, pool=10),
        max_retries=0,
    )
    vectors = []
    try:
        for start in range(0, len(texts), 64):
            response = client.embeddings.create(model=os.getenv("OPENAI_EMBEDDING_MODEL", "nomic-embed-text"), input=texts[start:start + 64])
            vectors.extend(item.embedding for item in response.data)
    except Exception as exc:
        if isinstance(exc, (httpx.TimeoutException,)) or exc.__class__.__name__ in {"APITimeoutError", "APIConnectionError"}:
            raise RuntimeError(f"{provider} timed out or could not connect. Check the endpoint and that the embedding model is available.") from exc
        raise RuntimeError(f"{provider} failed. Check the endpoint and configured embedding model.") from exc
    return vectors


def _extract_page_text(page, page_number: int) -> tuple[str, bool]:
    text = page.get_text()
    compact_text = re.sub(r"\s+", "", text)
    if len(compact_text) >= MIN_SELECTABLE_TEXT_CHARACTERS or not page.get_images(full=True):
        return text, False

    tessdata_cmd = os.getenv("TESSERACT_CMD", "tesseract")
    if not shutil.which(tessdata_cmd):
        raise OCRUnavailableError(
            "This PDF contains scanned pages, but Tesseract OCR is unavailable. "
            "Install Tesseract, add it to PATH (or set TESSERACT_CMD), and try again. "
            "Text-based PDFs do not require OCR."
        )

    try:
        text_page = page.get_textpage_ocr(
            language=os.getenv("PDF_OCR_LANGUAGE", "eng"),
            dpi=int(os.getenv("PDF_OCR_DPI", "300")),
        )
        return page.get_text("text", textpage=text_page), True
    except Exception as exc:
        raise OCRProcessingError(
            f"Tesseract OCR could not process PDF page {page_number}. "
            "Check that the configured language data is installed and retry."
        ) from exc


def ingest_pdf(filename: str, content: bytes) -> dict:
    document = None
    try:
        document = pymupdf.open(stream=content, filetype="pdf")
        if document.needs_pass:
            raise ValueError("This PDF is password-protected. Remove its password before uploading.")
        pages = []
        ocr_pages = []
        for page_number, page in enumerate(document, start=1):
            page_text, used_ocr = _extract_page_text(page, page_number)
            pages.append(page_text)
            if used_ocr:
                ocr_pages.append(page_number)
    except (ValueError, OCRUnavailableError, OCRProcessingError):
        raise
    except Exception as exc:
        raise ValueError("The PDF could not be read. Check that it is a valid, unencrypted PDF.") from exc
    finally:
        if document is not None:
            document.close()
    if not any(page.strip() for page in pages):
        raise ValueError(
            "No readable text was extracted. Check that the PDF contains text or scanned page images "
            "and that the configured OCR language data is installed."
        )
    # Chunk within page boundaries so RAG evidence can point back to a real page.
    chunks = []
    for page_number, page_text in enumerate(pages, start=1):
        page_text = page_text.strip()
        chunks.extend({"text": page_text[start:start + 1200], "page_start": page_number, "page_end": page_number}
                      for start in range(0, len(page_text), 1000))
    document_id = str(uuid.uuid4())
    ids = [f"{document_id}-{i}" for i in range(len(chunks))]
    try:
        texts = [chunk["text"] for chunk in chunks]
        _collection().add(ids=ids, documents=texts, embeddings=_embed(texts), metadatas=[{"document_id": document_id, "name": filename, "page_start": chunk["page_start"], "page_end": chunk["page_end"], "ocr_used": chunk["page_start"] in ocr_pages} for chunk in chunks])
    except (RuntimeError, ValueError):
        raise
    except Exception as exc:
        raise RuntimeError("Could not store the embedded PDF in ChromaDB. Check the vector database path and embedding dimensions.") from exc
    save_document(document_id, filename, len(chunks))
    return {
        "id": document_id, "name": filename, "chunks": len(chunks), "pages": len(pages),
        "ocr_used": bool(ocr_pages), "ocr_pages": ocr_pages,
    }


def retrieve_document_chunks(query: str, limit: int = 4) -> list[dict]:
    try:
        collection = _collection()
        count = collection.count()
        if count == 0:
            return []
        result = collection.query(query_embeddings=_embed([query]), n_results=min(limit, count), include=["documents", "metadatas", "distances"])
    except RuntimeError:
        raise
    except Exception as exc:
        raise RuntimeError("Could not retrieve PDF evidence from ChromaDB. Check the vector database and embedding dimensions.") from exc
    matches = []
    distances = (result.get("distances") or [[]])[0]
    for index, (text, metadata) in enumerate(zip(result["documents"][0], result["metadatas"][0])):
        matches.append({
            "text": text,
            "name": metadata.get("name", "Uploaded PDF"),
            "page_start": metadata.get("page_start"),
            "page_end": metadata.get("page_end"),
            "ocr_used": bool(metadata.get("ocr_used", False)),
            "distance": distances[index] if index < len(distances) else None,
        })
    return matches
