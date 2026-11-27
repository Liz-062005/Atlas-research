"""Evidence-first extraction and comparison over retrieved research records."""

import json
import logging
import os
import re
import uuid
from datetime import datetime, timezone

from backend.services.documents import retrieve_document_chunks
from backend.services.research import ACADEMIC_DOMAINS, _is_academic_article_url, _post_json, _search
from backend.services.storage import save_gap_analysis

logger = logging.getLogger(__name__)

PAPER_FIELDS = (
    "authors", "year", "objective", "methodology", "dataset_or_sample",
    "technologies", "algorithms", "explainability_techniques", "key_findings", "limitations", "future_directions",
)
LIMITATION_TERMS = re.compile(r"\b(limitations?|limited to|limited by|future (?:work|research|studies)|further (?:work|research|studies)|remains? to be (?:explored|studied|investigated)|should be (?:explored|studied|investigated)|not (?:yet )?(?:evaluated|investigated|examined|validated|studied)|lack of (?:data|research|evaluation|validation)|underexplored|unexplored)\b", re.I)
CONTRIBUTION_TERMS = re.compile(r"\b(?:we (?:propose|present|introduce|develop|evaluate|compare|implement|use)|this (?:study|paper|work) (?:proposes|presents|introduces|evaluates|compares|uses)|evaluated?\s+\d+|nine (?:machine learning|ml|deep learning|dl)|shap|lime|deeplift)\b", re.I)
GAP_ASSERTION_TERMS = re.compile(r"\b(?:limitations?\s+(?:is|are|was|were|include|included|concerns?|of)\b|limited\s+to\b|limited\s+by\b|future\s+(?:work|research|studies)\s+(?:should|could|needs?\s+to)\b|further\s+(?:work|research|studies)\s+(?:should|could|needs?\s+to)\b|remains?\s+to\s+be\b|not\s+(?:yet\s+)?(?:evaluated|investigated|examined|validated|studied)\b|lack\s+of\s+(?:data|research|evaluation|validation)\b|only\s+(?:one|a single|\d+)\b|single\s+(?:site|center|centre|dataset|cohort|institution)\b)", re.I)
METRIC_TERMS = re.compile(r"\b(?:accuracy|precision|recall|specificity|sensitivity|f1(?:[- ]score)?|auc(?:[- ]roc)?|roc[- ]auc|mcc|false positive rate|false negative rate|rmse|mae)\b", re.I)
GAP_GENERIC_TERMS = {"potential", "research", "paper", "study", "studies", "work", "area", "issue", "gap", "gaps", "evidence", "support", "supported", "unverified", "future", "further", "need", "needs", "should", "could", "might", "would", "missing", "unaddressed", "limited", "limitation", "limitations", "suggested", "reported", "identified", "possible", "across", "based", "evaluated", "evaluation", "found", "recommends", "recommend", "source", "states", "stated"}
STRUCTURED_FIELDS = (
    "research_problem", "dataset", "methodology", "algorithms",
    "explainability_techniques", "main_findings", "limitations", "future_directions",
)
FIELD_EVIDENCE_PATTERNS = {
    "research_problem": re.compile(r"\b(?:problem|challenge|issue|importance|need for|fraud detection|fraudulent activities?)\b", re.I),
    "dataset": re.compile(r"\b(?:dataset|data set|corpus|database|PaySim|IEEE.?CIS|transactions? dataset|samples? of)\b", re.I),
    "methodology": re.compile(r"\b(?:method(?:ology)?|approach|framework|algorithm|classifier|ensemble|we (?:use|used|employ|employed|apply|applied|combine|combined|compare|compared|evaluate|evaluated|train|trained))\b", re.I),
    "algorithms": re.compile(r"\b(?:random forest|XGBoost|LightGBM|CatBoost|AdaBoost|Extra Trees|SVM|support vector|CNN|RNN|GNN|LSTM|TabTransformer|decision tree|neural network|logistic regression|k.?nearest)\b", re.I),
    "explainability_techniques": re.compile(r"\b(?:SHAP|LIME|DeepLIFT|Grad.?CAM|ANCHORS?|DICE|integrated gradients|DeepSHAP|explainab(?:le|ility)|feature attribution)\b", re.I),
    "main_findings": re.compile(r"\b(?:results?|findings?|demonstrat(?:e|es|ed)|achiev(?:e|es|ed)|outperform(?:s|ed)?)\b", re.I),
    "limitations": re.compile(r"\b(?:limitations?\b.{0,100}\b(?:include|are|is|were|was|of this|in this)|(?:this|our|the) (?:study|paper|work|evaluation|dataset|sample) (?:is|was|are|were) limited\b|limited to\b|limited by\b|not (?:yet )?(?:evaluated|investigated|examined|validated|studied|tested)\b|(?:we|our study|this study) did not (?:evaluate|investigate|examine|validate|test|study)\b|only (?:one|a single|\d+) (?:dataset|site|center|centre|cohort|institution|sample)\b|single (?:dataset|site|center|centre|cohort|institution)\b|lack of (?:data|coverage|samples?|validation|evaluation|testing)\b)", re.I),
    "future_directions": re.compile(r"\b(?:(?:future|further) (?:work|research|studies|directions?)\b.{0,100}\b(?:should|could|needs? to|recommend(?:s|ed)?|suggest(?:s|ed)?|propose(?:s|d)?|include(?:s|d)?)\b|(?:recommend(?:s|ed)?|suggest(?:s|ed)?|propose(?:s|d)?)\b.{0,50}\b(?:future|further) (?:work|research|studies|directions?)\b|should be (?:explored|studied|investigated|evaluated|tested)|remains? to be (?:explored|studied|investigated|evaluated|tested))", re.I),
}


def _parse_model_object(raw: str) -> dict:
    if not isinstance(raw, str):
        raise ValueError("Ollama response content was not text")
    decoder = json.JSONDecoder()
    for index, character in enumerate(raw):
        if character == "{":
            try:
                value, _ = decoder.raw_decode(raw[index:])
            except json.JSONDecodeError:
                continue
            if isinstance(value, dict):
                return value
    raise ValueError("Ollama did not return a valid JSON object")


def _validate_paper_extraction(value: dict, source_id: str, source_text: str) -> dict:
    fields = value.get("fields")
    if set(value) != {"fields"} or not isinstance(fields, dict) or set(fields) != set(STRUCTURED_FIELDS):
        raise ValueError("Ollama JSON does not match the paper extraction schema")
    checked = {}
    sanitized_fields = []
    for field in STRUCTURED_FIELDS:
        evidence = fields[field]
        if not isinstance(evidence, list) or len(evidence) > 1 or not all(isinstance(quote, str) for quote in evidence):
            raise ValueError(f"Ollama JSON field {field} must be an array with at most one exact excerpt")
        verified = _verified_quotes(evidence, source_text)
        verified = [quote for quote in verified if FIELD_EVIDENCE_PATTERNS[field].search(quote)]
        if evidence and not verified:
            sanitized_fields.append(field)
        checked[field] = verified
    # Bind the validated extraction to the record that was sent in this isolated call.
    return {"source_id": source_id, "fields": checked, "sanitized_fields": sanitized_fields}


def _extract_paper_json(record: dict) -> dict:
    """Extract one paper at a time; repair malformed JSON once, then use verified fallback."""
    base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    local = base.startswith(("http://localhost", "http://127.0.0.1"))
    key = os.getenv("OPENAI_API_KEY") or ("ollama" if local else "")
    if not key:
        raise ValueError("Analysis requires OPENAI_API_KEY or a configured local OpenAI-compatible endpoint.")
    source_id = record["source_id"]
    abstract_text = (record.get("abstract") or "")[:2500]
    page_text = (record.get("text") or "")[:2500]
    evidence_text = "\n".join(part for part in (abstract_text, page_text) if part)
    schema_prompt = (
        "Extract facts from exactly one supplied research paper. Return only one valid JSON object, no markdown. "
        "The top level must contain only fields. fields must contain exactly: "
        + ", ".join(STRUCTURED_FIELDS)
        + '. Each field value is an array containing zero or one exact verbatim source sentence. '
        + "Use an empty array when unsupported. Do not paraphrase or add facts. "
        + "Every populated field must contain an exact excerpt copied from this paper's supplied abstract or page text. "
        + "Do not use knowledge from other papers or infer missing dataset/method/results. "
        + "Do not label page text as full paper review. Do not return or refer to any source ID; the request contains one paper only."
    )
    repair_prompt = (
        "Your previous response failed JSON/schema validation. Return only a corrected JSON object matching the required schema. "
        "Do not add prose, markdown, extra keys, or unsupported claims. Use an empty array where unsure. "
        + schema_prompt
    )
    ollama_format = {
        "type": "object",
        "additionalProperties": False,
        "required": ["fields"],
        "properties": {
            "fields": {
                "type": "object",
                "additionalProperties": False,
                "required": list(STRUCTURED_FIELDS),
                "properties": {
                        field: {"type": "array", "maxItems": 1, "items": {"type": "string", "maxLength": 700}}
                    for field in STRUCTURED_FIELDS
                },
            },
        },
    }
    for attempt in range(2):
        prompt = schema_prompt if attempt == 0 else repair_prompt
        messages = [
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps({
                    "source_id": source_id, "title": record.get("title"),
                    "source_url": record.get("url"),
                    "abstract": abstract_text or "Not reported",
                    "retrieved_page_text": page_text or "Not reported",
                }, ensure_ascii=False)},
            ]
        if local:
            # Ollama's native JSON mode avoids the unreliable OpenAI-compatible
            # response_format path previously used for small local models.
            request = {
                "model": os.getenv("OPENAI_MODEL", "llama3.2:1b"),
                "stream": False, "format": ollama_format,
                "options": {"temperature": 0, "num_predict": 1100},
                "messages": messages,
            }
            request_url = f"{base.split('/v1', 1)[0]}/api/chat"
            request_headers = {}
            provider = "Ollama paper extraction"
        else:
            request = {
                "model": os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                "temperature": 0, "max_tokens": 1100,
                "response_format": {"type": "json_object"},
                "messages": messages,
            }
            request_url = f"{base}/chat/completions"
            request_headers = {"Authorization": f"Bearer {key}"}
            provider = "LLM paper extraction"
        response = _post_json(
            request_url, request, request_headers,
            provider=provider,
            connect_timeout=5 if local else 10, read_timeout=120 if local else 90,
            retries=0, retry_http_statuses=(),
        )
        try:
            raw = response["message"]["content"] if local else response["choices"][0]["message"]["content"]
            source_text = "\n".join(part for part in (record.get("title") or "", record.get("abstract") or "", evidence_text) if part)
            parsed = _validate_paper_extraction(_parse_model_object(raw), source_id, source_text)
            parsed["attempts"] = attempt + 1
            return parsed
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            if attempt == 1:
                raise RuntimeError("Ollama paper extraction failed JSON/schema validation after one repair attempt") from exc
            logger.warning("Ollama extraction JSON/schema validation failed for %s (%s); trying one repair", source_id, exc)
    raise RuntimeError("Ollama paper extraction failed")


def _to_clean_paper_payload(extraction: dict) -> dict:
    fields = extraction["fields"]
    evidence_key = {
        "research_problem": "objective",
        "dataset": "dataset_or_sample",
        "methodology": "methodology",
        "algorithms": "algorithms",
        "explainability_techniques": "explainability_techniques",
        "main_findings": "key_findings",
        "limitations": "limitations",
        "future_directions": "future_directions",
    }
    quotes = {evidence_key[key]: fields[key] for key in STRUCTURED_FIELDS}
    quotes["research_problem"] = fields["research_problem"]
    extracted = {
        "field_quotes": quotes,
        "structured_extraction_status": "ollama_validated",
        "structured_extraction_attempts": extraction.get("attempts", 1),
        "structured_extraction_sanitized_fields": extraction.get("sanitized_fields", []),
    }
    for field in ("algorithms", "explainability_techniques"):
        extracted[field] = []
    return extracted


def _model_json(topic: str, evidence: list[dict]) -> dict:
    base = os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
    local = base.startswith(("http://localhost", "http://127.0.0.1"))
    key = os.getenv("OPENAI_API_KEY") or ("ollama" if local else "")
    if not key:
        raise ValueError("Analysis requires OPENAI_API_KEY or a configured local OpenAI-compatible endpoint.")
    prompt = """Extract only stated facts from supplied evidence. Return compact JSON, at most 20 papers and three gap candidates. Every factual paper field needs an exact verbatim field_quotes excerpt, otherwise null or []. Copy author/year only from retrieval metadata. Use objective for research problem; distinguish methodology, dataset_or_sample, algorithms, explainability_techniques, key_findings, limitations and future_directions. Put algorithm/tool names in technologies too when useful. Separate findings, methodologies, limitations and future directions. A contribution (models evaluated, explainability tools used, etc.) is not itself a gap. Propose a gap only when a source explicitly states an unmet or uninvestigated area; do not infer novelty from absence. Gap evidence entries are {source_id, polarity: supports|contradicts, quote}, exact text and supplied IDs only. Do not treat one numeric result as proof of a broad claim. Return JSON with papers, gaps (description, significance, evidence, recommendation) and summary. Do not make rows for non-paper pages."""
    model_request = {
        "model": os.getenv("OPENAI_MODEL", "llama3.2:1b"),
        "temperature": 0.1,
        "max_tokens": 5000,
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": f"Research question: {topic}\nEvidence records:\n{json.dumps(evidence, ensure_ascii=False)}"},
        ],
    }
    # The small local model intermittently returns HTTP 500 with constrained JSON
    # output. The prompt and parser below still require and validate a JSON object.
    if not local:
        model_request["response_format"] = {"type": "json_object"}
    response = _post_json(f"{base}/chat/completions", model_request, {"Authorization": f"Bearer {key}"}, provider="Ollama chat" if local else "LLM chat", connect_timeout=5 if local else 10, read_timeout=300 if local else 180, retries=1, retry_http_statuses=())
    try:
        raw = response["choices"][0]["message"]["content"]
        decoder = json.JSONDecoder()
        for index, character in enumerate(raw):
            if character == "{":
                try:
                    value, _ = decoder.raw_decode(raw[index:])
                    if isinstance(value, dict):
                        return value
                except json.JSONDecodeError:
                    continue
        raise json.JSONDecodeError("No JSON object found", raw, 0)
    except (KeyError, IndexError, TypeError, json.JSONDecodeError) as exc:
        raise RuntimeError("The language model returned invalid structured research analysis") from exc


def _normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def _year_from_published_date(value) -> int | None:
    if not isinstance(value, str):
        return None
    match = re.match(r"^((?:19|20)\d{2})(?:-\d{2}-\d{2})?(?:T|$)", value)
    return int(match.group(1)) if match else None


def _title_metadata(title: str) -> tuple[str, list[str], int | None]:
    """Split only an explicit trailing author, author, year search-title suffix."""
    match = re.search(r"\s+-\s+((?:[A-Z][^,]{2,},\s*)+[A-Z][^,]{2,}),\s*((?:19|20)\d{2})\s*$", title)
    if not match:
        return title, [], None
    candidate_names = [part.strip() for part in match.group(1).split(",")]
    if len(candidate_names) < 2 or not all(re.fullmatch(r"[A-Z][A-Za-zÀ-ÖØ-öø-ÿ.'’ -]{2,}", name) for name in candidate_names):
        return title, [], None
    return title[:match.start()].strip(), candidate_names, int(match.group(2))


def _verified_quotes(quotes, text: str) -> list[str]:
    if not isinstance(quotes, list):
        quotes = [quotes] if isinstance(quotes, str) else []
    normalized_text = _normalize(text)
    valid = []
    for quote in quotes:
        if isinstance(quote, str) and quote.strip() and _normalize(quote) in normalized_text:
            if quote.strip() not in valid:
                valid.append(quote.strip())
    return valid


def _fallback_field_quotes(record: dict) -> dict:
    """Select exact sentences from a retrieved abstract/page when Ollama is unavailable."""
    abstract = record.get("abstract") or ""
    text = abstract or record.get("text", "")
    sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+|\n+", text) if sentence.strip()]
    patterns = {
        "objective": re.compile(r"\b(?:aim|objective|purpose|this (?:study|paper|work) (?:aims|proposes|presents|develops|investigates|examines))\b", re.I),
        "research_problem": re.compile(r"\b(?:problem|challenge|issue|importance|need for|fraud detection is|fraud remains|fraudulent activities? (?:lead|cause|undermine))\b", re.I),
        "methodology": re.compile(r"\b(?:methodology|methods? (?:used|applied|employed)|method (?:uses|used|consists|is)|approach|framework|algorithm|classifier|ensemble|we use|we employ|we apply|we train|we combine|we compare|we compared|we evaluate|we evaluated|we propose a)\b", re.I),
        "dataset_or_sample": re.compile(r"\b(?:dataset|data set|PaySim|IEEE.?CIS|European cardholder|trained on|evaluated on|experiments? on)\b", re.I),
        "algorithms": re.compile(r"\b(?:random forest|XGBoost|LightGBM|CatBoost|AdaBoost|Extra Trees|SVM|support vector|CNN|RNN|GNN|LSTM|TabTransformer|decision tree|neural network|logistic regression|k.?nearest)\b", re.I),
        "explainability_techniques": re.compile(r"\b(?:SHAP|LIME|DeepLIFT|Grad.?CAM|ANCHORS?|DICE|integrated gradients|DeepSHAP|attention mechanism|feature attribution|explainab(?:le|ility))\b", re.I),
        "key_findings": re.compile(r"\b(?:results? (?:show|indicate|demonstrate)|we found|findings? (?:show|indicate|demonstrate)|outperform(?:ed|s)?|achiev(?:e|ed|es))\b", re.I),
        "limitations": FIELD_EVIDENCE_PATTERNS["limitations"],
        "future_directions": FIELD_EVIDENCE_PATTERNS["future_directions"],
    }
    title = _normalize(record.get("title", ""))
    usable = [sentence for sentence in sentences if not sentence.casefold().lstrip().startswith("title:") and _normalize(sentence) != title and not _normalize(sentence).startswith(title + " |")]
    selected = {field: [sentence for sentence in usable if pattern.search(sentence)][:3] for field, pattern in patterns.items()}
    selected["methodology"] = [sentence for sentence in selected["methodology"] if not re.match(r"^(?:concluding remarks?|in conclusion|conclusion|results?|findings?)\b", sentence, re.I)]
    dataset_phrases = []
    for sentence in selected["dataset_or_sample"]:
        for pattern in (
            r"\b[A-Z][\w-]*(?:\s+[A-Z][\w-]*){0,4}\s+Dataset(?:\s+from\s+[A-Za-z]+)?\b",
            r"\bdataset\s+of\s+[\d,]+\s+transactions?\b",
            r"\b(?:one|two|three|four|five|\d+)\s+datasets?\b",
            r"\bPaySim\b", r"\bIEEE[- ]?CIS\b",
        ):
            match = re.search(pattern, sentence, 0 if pattern.startswith(r"\b[A-Z]") else re.I)
            if match and match.group(0) not in dataset_phrases:
                dataset_phrases.append(match.group(0))
    selected["dataset_or_sample"] = dataset_phrases[:3]
    title = record.get("title", "")
    if title:
        for field in ("algorithms", "explainability_techniques"):
            if patterns[field].search(title) and not selected[field]:
                selected[field] = [title]
    return selected


def _excerpt_matches_gap(description: str, quote: str) -> bool:
    """Require at least one specific shared concept in a gap and its cited excerpt."""
    claim_terms = {term for term in re.findall(r"[a-z]{4,}", description.casefold()) if term not in GAP_GENERIC_TERMS}
    evidence_terms = set(re.findall(r"[a-z]{4,}", quote.casefold()))
    return bool(claim_terms.intersection(evidence_terms))


def _select_research_excerpt(text: str, topic: str, limit: int) -> str:
    """Keep exact source sentences that cover the question and study details."""
    sentences = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+|\n+", text) if sentence.strip()]
    if not sentences:
        return text[:limit]
    topic_terms = {word.casefold() for word in re.findall(r"[A-Za-z0-9-]{4,}", topic)}
    section_terms = {
        "limitation": 5, "limitations": 5, "future work": 5, "future research": 5,
        "future direction": 5, "objective": 3, "aim": 2, "method": 3,
        "dataset": 3, "sample": 2, "result": 3, "finding": 3, "conclusion": 2,
    }
    ranked = []
    for index, sentence in enumerate(sentences):
        lowered = sentence.casefold()
        score = sum(weight for term, weight in section_terms.items() if term in lowered)
        score += sum(1 for term in topic_terms if term in lowered)
        ranked.append((score, index, sentence))
    chosen = []
    used = 0
    for score, index, sentence in sorted(ranked, key=lambda row: (-row[0], row[1])):
        extra = len(sentence) + (1 if chosen else 0)
        if used + extra > limit:
            continue
        chosen.append((index, sentence))
        used += extra
    if not chosen:
        return text[:limit]
    return " ".join(sentence for _, sentence in sorted(chosen))


def _clean_paper(paper: dict, record: dict) -> dict:
    model_quotes = paper.get("field_quotes") if isinstance(paper.get("field_quotes"), dict) else {}
    fallback_quotes = _fallback_field_quotes(record)
    source_text = "\n".join(part for part in (record.get("title") or "", record.get("abstract") or "", record.get("text") or "") if part)
    quotes = {}
    for field in set(fallback_quotes) | set(model_quotes):
        quotes[field] = _verified_quotes(model_quotes.get(field), source_text) or fallback_quotes.get(field, [])
    structured_status = paper.get("structured_extraction_status", "fallback")
    evidence_scope = (
        "Ollama JSON schema and exact-source evidence validated; unsupported fields marked Not reported; abstract/retrieved page text only, full paper text was not verified."
        if structured_status == "ollama_validated"
        else "Fallback uses exact source metadata/sentences; abstract/retrieved page text only, full paper text was not verified."
    )
    cleaned = {
        "source_id": record["source_id"],
        # The displayed source title always comes from Tavily or the indexed document.
        "title": record["title"],
        "authors": [], "year": None, "objective": None, "research_problem": None, "methodology": None,
        "dataset_or_sample": None, "technologies": [], "key_findings": [],
        "algorithms": [], "explainability_techniques": [],
        "limitations": [], "future_directions": [], "evaluation_metrics": [],
        "source_title": record["title"], "url": record["url"],
        "kind": record["kind"], "publication_date": record["publication_date"],
        "excerpt": record["text"][:1600],
        "source_reference": record.get("source_reference", record["source_id"]),
        "relevance_class": record.get("relevance_class", "direct"),
        "retention_reason": record.get("retention_reason", "Relevant scholarly source."),
        "evidence_scope": evidence_scope,
        "field_evidence_basis": {}, "field_evidence": {},
        "extraction_status": "reference_only",
        "structured_extraction_status": structured_status,
        "structured_extraction_attempts": paper.get("structured_extraction_attempts", 0),
        "structured_extraction_sanitized_fields": paper.get("structured_extraction_sanitized_fields", []),
    }
    cleaned["authors"] = list(record.get("authors") or [])
    cleaned["year"] = record.get("year")
    cleaned["abstract"] = record.get("abstract")
    if cleaned["abstract"]:
        cleaned["field_evidence_basis"]["abstract"] = "Publisher/repository abstract metadata"
    if cleaned["authors"]:
        cleaned["field_evidence_basis"]["authors"] = record.get("authors_basis", "Publisher/repository metadata")
    if cleaned["year"]:
        cleaned["field_evidence_basis"]["year"] = record.get("year_basis", "Publisher/repository publication metadata")
    cleaned["field_evidence_basis"]["title"] = "Retrieved academic source metadata"
    cleaned["field_evidence"]["title"] = [cleaned["title"]]
    cleaned["evaluation_metrics"] = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+|\n+", record["text"]) if METRIC_TERMS.search(sentence) and len(sentence.strip()) <= 700][:8]
    for field in PAPER_FIELDS:
        verified = _verified_quotes(quotes.get(field), source_text)
        value = paper.get(field, [] if field in {"technologies", "algorithms", "explainability_techniques"} else None)
        if field in {"authors", "year"}:
            # These identity fields come from publisher metadata parsed during retrieval.
            # LLM extraction can mistake names/years in the references for the paper's own.
            continue
        elif field in {"technologies", "algorithms", "explainability_techniques"} and isinstance(value, list):
            cleaned[field] = [item for item in value if isinstance(item, str) and any(_normalize(item) in _normalize(quote) for quote in verified)]
            if field in {"algorithms", "explainability_techniques"} and not cleaned[field]:
                terms = _fallback_field_quotes(record).get(field, [])
                known_terms = (("Random Forest", "XGBoost", "LightGBM", "CatBoost", "AdaBoost", "Extra Trees", "SVM", "CNN", "CNNs", "RNN", "RNNs", "GNN", "GNNs", "LSTM", "LSTMs", "TabTransformer", "Decision Tree", "Neural Network", "Neural Networks", "Logistic Regression") if field == "algorithms" else ("SHAP", "LIME", "DeepLIFT", "Grad-CAM", "ANCHORS", "DICE", "Integrated Gradients", "DeepSHAP"))
                source_quotes = " ".join(verified or terms)
                if field == "algorithms":
                    cleaned[field] = [
                        term for term in known_terms
                        if (
                            re.search(r"(?:\bSVMs?\b|\bsupport vector machines?\b)", source_quotes, re.I)
                            if term == "SVM"
                            else re.search(rf"\b{re.escape(term)}\b", source_quotes, re.I)
                        )
                    ]
                else:
                    cleaned[field] = [term for term in known_terms if re.search(rf"\b{re.escape(term)}\b", source_quotes, re.I)]
        elif field in {"key_findings", "limitations", "future_directions"}:
            # Use exact source excerpts rather than model paraphrases in factual matrix cells.
            cleaned[field] = verified
        elif field in {"objective", "methodology", "dataset_or_sample"}:
            cleaned[field] = verified[0] if verified else None
        if verified and cleaned.get(field):
            abstract_text = record.get("abstract") or ""
            cleaned["field_evidence"][field] = verified
            title_text = record.get("title") or ""
            if all(_normalize(q) in _normalize(abstract_text) for q in verified):
                cleaned["field_evidence_basis"][field] = "Abstract"
            elif all(_normalize(q) in _normalize(title_text) for q in verified):
                cleaned["field_evidence_basis"][field] = "Title metadata"
            else:
                cleaned["field_evidence_basis"][field] = "Retrieved page text (not full-text verified)"
    problem_quotes = _verified_quotes(quotes.get("research_problem"), source_text)
    cleaned["research_problem"] = problem_quotes[0] if problem_quotes else cleaned["objective"]
    if problem_quotes:
        cleaned["field_evidence"]["research_problem"] = problem_quotes
        if all(_normalize(q) in _normalize(record.get("abstract") or "") for q in problem_quotes):
            cleaned["field_evidence_basis"]["research_problem"] = "Abstract"
        elif all(_normalize(q) in _normalize(record.get("title") or "") for q in problem_quotes):
            cleaned["field_evidence_basis"]["research_problem"] = "Title metadata"
        else:
            cleaned["field_evidence_basis"]["research_problem"] = "Retrieved page text (not full-text verified)"
    elif cleaned["objective"]:
        cleaned["field_evidence_basis"]["research_problem"] = cleaned["field_evidence_basis"].get("objective", "Retrieved page text (not full-text verified)")
        cleaned["field_evidence"]["research_problem"] = cleaned["field_evidence"].get("objective", [])
    quote_fields = ("objective", "methodology", "dataset_or_sample", "technologies", "algorithms", "explainability_techniques", "evaluation_metrics", "key_findings", "limitations", "future_directions")
    metadata_fields = ("authors", "year", "abstract")
    if any(cleaned[field] for field in quote_fields):
        cleaned["extraction_status"] = "quote_verified"
    elif any(cleaned[field] for field in metadata_fields):
        cleaned["extraction_status"] = "source_metadata"
    return cleaned


def _is_article_page(record: dict) -> bool:
    """Recognize publisher article URLs so model omissions don't erase valid references."""
    return _is_academic_article_url(record.get("url", ""))


def _prepare_evidence(web: list[dict], docs: list[dict], topic: str) -> list[dict]:
    records = []
    for i, item in enumerate(web, 1):
        title, title_authors, title_year = _title_metadata(item.get("title", ""))
        authors = item.get("authors") or title_authors
        published_year = _year_from_published_date(item.get("published_date"))
        year = item.get("year") or published_year or title_year
        records.append({
            "source_id": f"S{i}", "title": title, "url": item["url"],
            "authors": authors, "year": year, "abstract": item.get("abstract"),
            "authors_basis": "Explicit author suffix in retrieved search title" if title_authors and not item.get("authors") else "Publisher/repository metadata",
            "year_basis": "Explicit publication-year suffix in retrieved search title" if title_year and not item.get("year") and not published_year else "Publisher/repository publication metadata",
            "relevance_score": item.get("relevance_score"), "quality_score": item.get("quality_score"),
            "relevance_class": item.get("relevance_class", "direct"), "retention_reason": item.get("retention_reason", "Relevant scholarly source."),
            "source_reference": f"S{i}",
            "publication_date": item.get("published_date"), "text": _select_research_excerpt(item["excerpt"], topic, 1500), "kind": "web",
        })
    documents = {}
    for item in docs:
        documents.setdefault(item["name"], []).append(item["text"])
    records.extend({
        "source_id": f"D{i}", "title": name, "url": None, "publication_date": None,
        "text": _select_research_excerpt("\n\n".join(chunks), topic, 1800), "kind": "document",
    } for i, (name, chunks) in enumerate(documents.items(), 1))
    return records


def _explicit_limitation_gaps(records: list[dict], existing: list[dict]) -> list[dict]:
    """Create cited candidates only when a source explicitly describes an unmet area."""
    used_quotes = {_normalize(entry.get("quote", "")) for gap in existing for entry in gap.get("evidence", []) if isinstance(entry, dict)}
    grouped = {}
    for record in records:
        sentences = re.split(r"(?<=[.!?])\s+|\n+", record["text"])
        for sentence in sentences:
            quote = sentence.strip()
            if len(quote) < 35 or len(quote) > 700 or not LIMITATION_TERMS.search(quote) or not GAP_ASSERTION_TERMS.search(quote) or CONTRIBUTION_TERMS.search(quote):
                continue
            if len({term for term in re.findall(r"[a-z]{4,}", quote.casefold()) if term not in GAP_GENERIC_TERMS}) < 2:
                continue
            normalized = _normalize(quote)
            if quote not in _verified_quotes([quote], record["text"]):
                continue
            candidate = grouped.get(normalized)
            if candidate is None and normalized not in used_quotes:
                candidate = {
                "description": f"Unaddressed area explicitly reported: {quote}",
                "significance": "The source states this limitation or future direction; its wider significance needs corroboration across additional papers.",
                "status": "partially_supported",
                "supporting_source_ids": [],
                "contradicting_source_ids": [],
                "contradicting_source_count": 0,
                "evidence": [],
                "recommendation": "Check whether this limitation recurs across additional studies, then evaluate approaches that address it.",
                "assessment_basis": "Generated from an exact limitation or future-work statement; this does not establish novelty.",
                "reason": "Only one independent retrieved paper explicitly supports this unmet area.",
                }
                grouped[normalized] = candidate
            if candidate is not None and record["source_id"] not in candidate["supporting_source_ids"]:
                candidate["supporting_source_ids"].append(record["source_id"])
                candidate["evidence"].append({"source_id": record["source_id"], "polarity": "supports", "quote": quote})
            used_quotes.add(normalized)
    candidates = list(grouped.values())
    for candidate in candidates:
        candidate["supporting_source_count"] = len(candidate["supporting_source_ids"])
        independent_titles = {_normalize(record["title"]) for record in records if record["source_id"] in candidate["supporting_source_ids"]}
        if len(independent_titles) >= 2:
            candidate["status"] = "verified"
            candidate["reason"] = "The exact limitation excerpt recurs in at least two independent retrieved papers."
    return candidates[:6]


_GAP_SIGNAL_STOPWORDS = GAP_GENERIC_TERMS | {
    "this", "that", "these", "those", "with", "from", "were", "was", "have", "has", "been", "being",
    "into", "using", "used", "use", "based", "approach", "method", "methods", "model", "models",
    "study", "studies", "paper", "papers", "research", "fraud", "payment", "digital", "detection",
    "machine", "learning", "explainable", "explainability", "artificial", "intelligence", "results",
    "data", "dataset", "datasets", "transaction", "transactions", "their", "they", "which", "while",
}


def _gap_theme_tokens(text: str) -> set[str]:
    tokens = {
        token for token in re.findall(r"[a-z]{4,}", text.casefold())
        if token not in _GAP_SIGNAL_STOPWORDS
    }
    if re.search(r"\b(?:ensemble|stacking|hybrid|combined?|in conjunction)\b", text, re.I):
        tokens.add("combined")
    if re.search(r"\b(?:explainab(?:le|ility)|interpretab(?:le|ility)|SHAP|LIME|DeepLIFT)\b", text, re.I):
        tokens.add("interpretability")
    return tokens


def _existing_contribution_evidence(paper: dict, signal_tokens: set[str]) -> list[dict]:
    """Find exact matrix evidence that the same area is already represented."""
    entries = []
    title = paper.get("title")
    if isinstance(title, str) and len(signal_tokens & _gap_theme_tokens(title)) >= 1:
        entries.append({
            "source_id": paper["source_id"], "title": title, "url": paper.get("url"),
            "relevance_class": paper.get("relevance_class", "direct"), "evidence_type": "existing_contribution_metadata",
            "field": "title", "polarity": "contradicts", "quote": title,
        })
    for field in ("methodology", "algorithms", "explainability_techniques", "key_findings"):
        values = paper.get(field) or []
        if isinstance(values, str):
            values = [values]
        verified = set(paper.get("field_evidence", {}).get(field, []))
        for quote in values:
            if not isinstance(quote, str) or quote not in verified:
                continue
            shared = signal_tokens & _gap_theme_tokens(quote)
            if len(shared) >= 1:
                entries.append({
                    "source_id": paper["source_id"], "title": title, "url": paper.get("url"),
                    "relevance_class": paper.get("relevance_class", "direct"),
                    "evidence_type": "existing_contribution" if field != "key_findings" else "existing_finding",
                    "field": field, "polarity": "contradicts", "quote": quote,
                })
    return entries


def _compare_matrix_gap_signals(papers: list[dict], topic: str | None = None) -> dict:
    """Validate explicit signals and compare themes using only quote-checked matrix cells."""
    explicit_limitations = []
    future_directions = []
    signals = []
    adjacent_signals = []
    excluded_scope_signals = []
    for paper in papers:
        relevance = paper.get("relevance_class", "direct")
        for field, label, target in (
            ("limitations", "explicit_limitation", explicit_limitations),
            ("future_directions", "explicit_future_direction", future_directions),
        ):
            quotes = paper.get(field) or []
            if isinstance(quotes, str):
                quotes = [quotes]
            verified = set(paper.get("field_evidence", {}).get(field, []))
            for quote in quotes:
                if not isinstance(quote, str) or not quote.strip() or quote not in verified:
                    continue
                entry = {
                    "source_id": paper["source_id"], "title": paper["title"], "url": paper.get("url"),
                    "relevance_class": relevance, "evidence_type": label, "field": field, "quote": quote,
                }
                target.append(entry)
                payment_topic = bool(topic and re.search(r"\b(?:payment|transaction|credit card|mobile money)\b", topic, re.I))
                financial_statement_claim = bool(re.search(r"\bfinancial statement fraud\b", quote, re.I))
                payment_context_in_quote = bool(re.search(r"\b(?:payment|transaction|credit card|mobile money)\b", quote, re.I))
                if payment_topic and financial_statement_claim and not payment_context_in_quote:
                    excluded_scope_signals.append({
                        **entry,
                        "topic_alignment": "Excluded from gap support: the excerpt discusses financial-statement fraud without linking the direction to payment or transaction fraud.",
                    })
                    continue
                signal = {**entry, "tokens": _gap_theme_tokens(quote)}
                if relevance == "direct":
                    if len(signal["tokens"]) >= 2:
                        signals.append(signal)
                else:
                    adjacent_signals.append(signal)

    # Cluster only explicit limitation/future-direction evidence with at least
    # two shared, non-topic terms. Abstract omissions never create a signal.
    parents = list(range(len(signals)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    edges = {}
    for left in range(len(signals)):
        for right in range(left + 1, len(signals)):
            if signals[left]["source_id"] == signals[right]["source_id"]:
                continue
            shared = signals[left]["tokens"] & signals[right]["tokens"]
            minimum = min(len(signals[left]["tokens"]), len(signals[right]["tokens"]))
            if len(shared) >= 2 and len(shared) / minimum >= 0.3:
                edges[(left, right)] = shared
                root_left, root_right = find(left), find(right)
                if root_left != root_right:
                    parents[root_right] = root_left

    clusters = {}
    for index, signal in enumerate(signals):
        clusters.setdefault(find(index), []).append((index, signal))

    gaps = []
    for cluster in clusters.values():
        unique_ids = list(dict.fromkeys(signal["source_id"] for _, signal in cluster))
        if len(unique_ids) == 1:
            # Keep a single study's statement distinct from a cross-paper gap.
            for _, signal in cluster:
                paper = next(paper for paper in papers if paper["source_id"] == signal["source_id"])
                existing_contributions = _existing_contribution_evidence(paper, signal["tokens"])
                contradicting_ids = list(dict.fromkeys(entry["source_id"] for entry in existing_contributions))
                supporting_evidence = {key: signal[key] for key in ("source_id", "title", "url", "relevance_class", "evidence_type", "field", "quote")}
                gaps.append({
                    "description": f"Potential gap signal requiring cross-paper validation: {signal['quote']}",
                    "significance": "This is an explicit direction or limitation from one paper; it does not establish that the area is missing across the literature.",
                    "candidate_type": signal["evidence_type"], "status": "partially_supported",
                    "supporting_source_ids": [signal["source_id"]],
                    "contradicting_source_ids": contradicting_ids,
                    "supporting_source_count": 1,
                    "contradicting_source_count": len(contradicting_ids),
                    "evidence": [{**supporting_evidence, "polarity": "supports"}] + existing_contributions,
                    "adjacent_evidence": [],
                    "recommendation": "Compare this explicit statement against additional directly relevant studies before treating it as a research gap.",
                    "assessment_basis": "Single-paper signal from an exact, source-checked matrix excerpt; not a cross-paper gap finding.",
                    "reason": "One directly relevant paper states this limitation or future direction; cross-paper evidence is insufficient. Related same-paper contributions are shown as contradicting evidence where verified.",
                })
            continue

        overlap_counts = {}
        for left, right in edges:
            if any(index == left for index, _ in cluster) and any(index == right for index, _ in cluster):
                for token in edges[(left, right)]:
                    overlap_counts[token] = overlap_counts.get(token, 0) + 1
        shared_terms = {token for token, count in overlap_counts.items() if count >= 1}
        if not shared_terms:
            continue
        theme = " ".join(sorted(shared_terms))
        evidence = [{key: signal[key] for key in ("source_id", "title", "url", "relevance_class", "evidence_type", "field", "quote")} | {"polarity": "supports"} for _, signal in cluster]
        # A finding can show that a similar area has already been investigated.
        # It is counted as contrary evidence only when it names the same theme.
        contradicting = []
        for paper in papers:
            if paper.get("relevance_class", "direct") != "direct":
                continue
            contradicting.extend(_existing_contribution_evidence(paper, shared_terms))
        supporting_ids = list(dict.fromkeys(item["source_id"] for item in evidence))
        contradicting_ids = list(dict.fromkeys(item["source_id"] for item in contradicting))
        status = "supported" if len(supporting_ids) >= 2 and not contradicting_ids else "partially_supported"
        adjacent = []
        for signal in adjacent_signals:
            if len(shared_terms & signal["tokens"]) >= 2:
                adjacent.append({key: signal[key] for key in ("source_id", "title", "url", "relevance_class", "evidence_type", "field", "quote")})
        gaps.append({
            "description": f"Potential underexplored area across papers: source-reported limitations or future directions concerning {theme}.",
            "significance": "Multiple directly relevant papers explicitly identify related limitations or future directions. This indicates a recurring opportunity, but does not prove that no prior study addressed it.",
            "candidate_type": "inferred_cross_paper_gap", "status": status,
            "supporting_source_ids": supporting_ids, "contradicting_source_ids": contradicting_ids,
            "supporting_source_count": len(supporting_ids), "contradicting_source_count": len(contradicting_ids),
            "evidence": evidence + contradicting, "adjacent_evidence": adjacent,
            "recommendation": "Review the linked full papers and search for additional studies that directly test this area before claiming novelty.",
            "assessment_basis": "Theme inferred from exact, quote-checked limitations/future directions in multiple direct papers; adjacent sources are shown separately and excluded from counts.",
            "reason": ("At least two direct papers support the recurring theme, with no matching direct-paper finding retrieved." if status == "supported" else "Evidence supports an opportunity, but other direct-paper findings indicate related work has also been reported."),
        })

    return {
        "gaps": gaps[:10], "explicit_limitations": explicit_limitations,
        "future_directions": future_directions,
        "excluded_scope_signals": excluded_scope_signals,
        "note": "Only exact quote-checked matrix excerpts are used. Missing abstract fields are not evidence of absence. Adjacent papers are reported separately and excluded from direct evidence counts.",
    }


def run_gap_analysis(topic: str) -> dict:
    query = f"{topic} research paper study methodology findings limitations future research"
    web = _search(query, max_results=10, include_domains=ACADEMIC_DOMAINS)
    docs = retrieve_document_chunks(topic, limit=4)
    records = _prepare_evidence(web, docs, topic)
    extracted_papers = []
    ollama_successes = 0
    sanitized_field_count = 0
    ollama_failures = []
    for record in records:
        if record["kind"] != "web":
            continue
        try:
            extraction = _extract_paper_json(record)
            payload = _to_clean_paper_payload(extraction)
            ollama_successes += 1
            sanitized_field_count += len(extraction.get("sanitized_fields", []))
        except (RuntimeError, ValueError) as exc:
            logger.warning("Per-paper Ollama extraction fell back for %s: %s", record["source_id"], exc)
            payload = {"field_quotes": {}, "structured_extraction_status": "fallback"}
            ollama_failures.append(record["source_id"])
        extracted_papers.append({"source_id": record["source_id"], **payload})

    if records:
        if ollama_failures:
            summary = f"Per-paper Ollama extraction validated {ollama_successes} of {len(extracted_papers)} papers; {sanitized_field_count} unsupported/misclassified fields were marked Not reported; {len(ollama_failures)} papers used exact-source fallback after one repair attempt. Cross-paper gap candidates are derived only from explicit quoted limitations/future directions."
        else:
            summary = f"Per-paper Ollama extraction returned schema-valid, source-checked JSON for all {ollama_successes} papers; {sanitized_field_count} unsupported/misclassified fields were marked Not reported. Cross-paper gap candidates are derived only from explicit quoted limitations/future directions."
        analysis = {"papers": extracted_papers, "gaps": [], "summary": summary}
    else:
        analysis = {"papers": [], "gaps": [], "summary": "No relevant web results or uploaded-document passages were retrieved. Refine the topic or add research documents."}
    by_id = {record["source_id"]: record for record in records}

    papers = []
    seen = set()
    seen_titles = set()
    for paper in analysis.get("papers", []):
        sid = paper.get("source_id") if isinstance(paper, dict) else None
        record = by_id.get(sid)
        if record is None or sid in seen:
            continue
        seen.add(sid)
        cleaned_paper = _clean_paper(paper, record)
        title_key = _normalize(cleaned_paper["title"])
        if title_key in seen_titles:
            continue
        seen_titles.add(title_key)
        papers.append(cleaned_paper)

    # Keep one row per retrieved academic paper, even when the model declines to
    # extract fields. Blank cells remain unreported; no facts are inferred here.
    if not papers:
        for record in records:
            if record["kind"] == "web" and _is_article_page(record):
                papers.append(_clean_paper({}, record))
    else:
        paper_ids = {paper["source_id"] for paper in papers}
        paper_titles = {_normalize(paper["title"]) for paper in papers}
        for record in records:
            title_key = _normalize(record["title"])
            if record["kind"] == "web" and _is_article_page(record) and record["source_id"] not in paper_ids and title_key not in paper_titles:
                papers.append(_clean_paper({}, record))
                paper_ids.add(record["source_id"])
                paper_titles.add(title_key)

    gaps = []
    unverified_candidates = []
    for gap in analysis.get("gaps", []):
        if not isinstance(gap, dict):
            continue
        valid_evidence = []
        for item in gap.get("evidence", []):
            if not isinstance(item, dict):
                continue
            sid = item.get("source_id")
            polarity = item.get("polarity")
            record = by_id.get(sid)
            quote = item.get("quote")
            if record and polarity in {"supports", "contradicts"} and quote in _verified_quotes([quote], record["text"]) and _excerpt_matches_gap(gap.get("description", ""), quote):
                valid_evidence.append({"source_id": sid, "polarity": polarity, "quote": quote})
        supporting = list(dict.fromkeys(item["source_id"] for item in valid_evidence if item["polarity"] == "supports"))
        contradicting = list(dict.fromkeys(item["source_id"] for item in valid_evidence if item["polarity"] == "contradicts"))
        independent_support = {_normalize(by_id[sid]["title"]) for sid in supporting if sid in by_id}
        status = "supported" if len(independent_support) >= 2 and not contradicting else ("partially_supported" if supporting and not contradicting else "unverified")
        validated_gap = {
            "description": gap.get("description") or "Potential unresolved question requiring further review",
            "significance": gap.get("significance") or "Significance has not been established by the retrieved evidence.",
            "status": status,
            "supporting_source_ids": supporting,
            "contradicting_source_ids": contradicting,
            "supporting_source_count": len(supporting),
            "contradicting_source_count": len(contradicting),
            "evidence": valid_evidence,
            "recommendation": gap.get("recommendation") or "Review the cited sources and refine the research question.",
            "assessment_basis": "Exact excerpts were checked against retrieved source text. Supported requires support from at least two independent papers and no retrieved contradiction.",
            "reason": "Supported by at least two independent source excerpts." if status == "supported" else "Supported by one independent source only; further corroboration is required." if status == "partially_supported" else "No exact supporting excerpts were verified, or retrieved evidence contradicts the claim.",
        }
        if supporting:
            gaps.append(validated_gap)
        else:
            unverified_candidates.append({**validated_gap, "reason": "No exact supporting excerpt from the retrieved records could be verified; this candidate is not promoted to a research gap."})

    gap_validation = _compare_matrix_gap_signals(papers, topic)
    gaps.extend(gap_validation["gaps"])

    for paper in papers:
        paper["identified_gaps"] = [
            {"description": gap["description"], "status": gap["status"]}
            for gap in gaps if paper["source_id"] in gap["supporting_source_ids"] + gap["contradicting_source_ids"]
        ]

    retrieval_audit = getattr(web, "audit", {})
    item = {
        "id": str(uuid.uuid4()), "topic": topic,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "summary": analysis.get("summary", ""), "gaps": gaps, "papers": papers,
        "research_gap_validation": {key: value for key, value in gap_validation.items() if key != "gaps"},
        "unverified_candidates": unverified_candidates,
        "sources": records,
        "retrieval_audit": retrieval_audit,
        "comparative_evidence": compare_paper_records({"papers": papers, "gaps": gaps}, [paper["source_id"] for paper in papers]) if len(papers) >= 2 else None,
        "evidence_strength": "Limited" if len(records) < 3 else "Based on retrieved sources",
        "confidence_note": "Qualitative labels reflect retrieved, quote-checked evidence only. They do not establish novelty or statistical confidence. Rows marked reference-only preserve a verified publisher link when no study details passed quote verification; those fields remain unreported.",
    }
    save_gap_analysis(item)
    return item


def compare_paper_records(item: dict, paper_ids: list[str]) -> dict:
    selected_ids = set(paper_ids)
    papers = [paper for paper in item["papers"] if paper["source_id"] in selected_ids]
    if len(papers) < 2:
        raise ValueError("Select at least two extracted papers to compare")
    fields = ("objective", "methodology", "dataset_or_sample", "technologies", "evaluation_metrics", "key_findings", "limitations", "future_directions")
    similarities = []
    differences = []
    insufficient_data = []
    for field in fields:
        normalized = {}
        for paper in papers:
            values = paper.get(field) or []
            if not isinstance(values, list):
                values = [values]
            normalized[paper["source_id"]] = {_normalize(value): value for value in values if isinstance(value, str) and value.strip()}
        common = set.intersection(*(set(values) for values in normalized.values())) if normalized else set()
        if common:
            similarities.append({"field": field, "items": [{"source_id": paper["source_id"], "evidence": normalized[paper["source_id"]][value]} for value in sorted(common) for paper in papers]})
        distinct_values = set().union(*(set(values) for values in normalized.values()))
        if len(distinct_values) > 1:
            differences.append({"field": field, "papers": [{"source_id": paper["source_id"], "title": paper["title"], "evidence": paper.get(field) or []} for paper in papers]})
        available = sum(bool(values) for values in normalized.values())
        if available < 2:
            insufficient_data.append({"field": field, "papers_with_verified_data": available, "selected_papers": len(papers)})
    included_ids = {paper["source_id"] for paper in papers}
    limitations = [{"source_id": paper["source_id"], "title": paper["title"], "evidence": paper.get("limitations") or []} for paper in papers]
    opportunities = [gap for gap in item["gaps"] if included_ids.intersection(gap["supporting_source_ids"] + gap["contradicting_source_ids"])]
    conflicts = []
    negation = re.compile(r"\b(?:does not|do not|did not|is not|are not|was not|were not|not|never|fails? to|failed to|no)\b", re.I)
    def remove_negation(match):
        phrase = match.group(0)
        return re.sub(r"\s+not$", "", phrase, flags=re.I) if phrase.casefold().endswith(" not") else " "
    for left_index, left in enumerate(papers):
        for right in papers[left_index + 1:]:
            for left_claim in left.get("key_findings", []):
                for right_claim in right.get("key_findings", []):
                    left_negative = bool(negation.search(left_claim))
                    right_negative = bool(negation.search(right_claim))
                    if left_negative == right_negative:
                        continue
                    left_base = _normalize(negation.sub(remove_negation, left_claim))
                    right_base = _normalize(negation.sub(remove_negation, right_claim))
                    left_base = re.sub(r"[^\w ]", " ", left_base)
                    right_base = re.sub(r"[^\w ]", " ", right_base)
                    if " ".join(left_base.split()) and " ".join(left_base.split()) == " ".join(right_base.split()):
                        conflicts.append({"papers": [{"source_id": left["source_id"], "title": left["title"], "evidence": left_claim}, {"source_id": right["source_id"], "title": right["title"], "evidence": right_claim}], "assessment": "The retrieved excerpts express the same normalized statement with opposite explicit negation; check study context before treating results as comparable."})
    return {"papers": papers, "similarities": similarities, "common_findings": [row for row in similarities if row["field"] == "key_findings"], "differences": differences, "conflicting_findings": conflicts, "insufficient_data": insufficient_data, "limitations": limitations, "recurring_limitations": [row for row in similarities if row["field"] == "limitations"], "research_opportunities": opportunities, "underinvestigated_areas": opportunities}
