"""PDF text extraction, chunking, Chroma persistence, and semantic retrieval."""

import os
import uuid

import chromadb
import pymupdf
from openai import OpenAI
import httpx

from backend.services.storage import save_document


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


def ingest_pdf(filename: str, content: bytes) -> dict:
    try:
        document = pymupdf.open(stream=content, filetype="pdf")
        pages = [page.get_text() for page in document]
    except Exception as exc:
        raise ValueError("The PDF could not be opened. Check that it is a valid, text-based PDF.") from exc
    if not any(page.strip() for page in pages):
        raise ValueError("No selectable text was found. Scanned PDFs need OCR, which is not enabled.")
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
        _collection().add(ids=ids, documents=texts, embeddings=_embed(texts), metadatas=[{"document_id": document_id, "name": filename, "page_start": chunk["page_start"], "page_end": chunk["page_end"]} for chunk in chunks])
    except (RuntimeError, ValueError):
        raise
    except Exception as exc:
        raise RuntimeError("Could not store the embedded PDF in ChromaDB. Check the vector database path and embedding dimensions.") from exc
    save_document(document_id, filename, len(chunks))
    return {"id": document_id, "name": filename, "chunks": len(chunks), "pages": len(pages)}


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
            "distance": distances[index] if index < len(distances) else None,
        })
    return matches
